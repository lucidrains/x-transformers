import math
import einx
import pytest
import torch
from torch import nn
from einops import einsum, rearrange, reduce, repeat

from x_transformers import (
    Attend,
    Attention,
    DualPolarPosEmb,
    DualRotaryPosEmb,
    FeedForward,
    JointAttention,
    JointFeedForward,
    RMSNorm,
    RotaryEmbedding,
    is_mps_flash_available,
    is_triton_flash_available,
    joint_attention,
    joint_feedforward,
    triton_flash_attention,
)
from x_transformers.x_transformers import (
    AlibiPositionalBias,
    PolarEmbedding,
    apply_polar_pos_emb,
    apply_rotary_pos_emb,
    apply_rotary_to_qk,
)

# helpers

def _naive_reference_joint_attn(attns, x, span_lens, span_types, mask = None, rotary_pos_emb = None):
    """Independent ground-truth reference for standard Attention modules."""
    b, n, _ = x.shape
    chunks = x.split(span_lens, dim = -2)
    qs, ks, vs = [], [], []

    for chunk, m in zip(chunks, span_types):
        a = attns[m]
        q = a.split_q_heads(a.to_q(chunk))
        k = a.split_k_heads(a.to_k(chunk))
        v = a.split_v_heads(a.to_v(chunk))
        if a.q_rmsnorm is not None:
            q = a.q_rmsnorm(q)
        if a.k_rmsnorm is not None:
            k = a.k_rmsnorm(k)
        qs.append(q)
        ks.append(k)
        vs.append(v)

    q = torch.cat(qs, dim = -2)
    k = torch.cat(ks, dim = -2)
    v = torch.cat(vs, dim = -2)

    if rotary_pos_emb is not None:
        q, k = apply_rotary_to_qk(q, k, rotary_pos_emb)

    attn_mask = rearrange(mask, 'b j -> b 1 1 j') if mask is not None else None

    out, _ = attns[0].attend(q, k, v, mask = attn_mask, causal = attns[0].causal)

    out_chunks = out.split(span_lens, dim = -2)
    y_chunks = []
    for oc, m in zip(out_chunks, span_types):
        a = attns[m]
        y_chunks.append(a.to_out(a.merge_heads(oc)))

    y = torch.cat(y_chunks, dim = -2)
    if mask is not None:
        y = einx.where('b n, b n d, -> b n d', mask, y, 0.)
    return y


# 1. Exact equivalence with single Attention

@pytest.mark.parametrize('causal', [False, True])
def test_single_modality_matches_attention_exactly(causal):
    torch.manual_seed(42)
    attn = Attention(dim = 32, heads = 4, dim_head = 16, causal = causal, qk_rmsnorm = True)
    joint = joint_attention(attn)
    assert isinstance(joint, JointAttention)

    rope = RotaryEmbedding(16)
    x = torch.randn(2, 12, 32, requires_grad = True)
    x_ref = x.detach().clone().requires_grad_(True)
    rotary = rope.forward_from_seq_len(12)
    mask = torch.ones(2, 12, dtype = torch.bool)
    mask[0, 10:] = False

    out_ref, inter_ref = attn(x_ref, mask = mask, rotary_pos_emb = rotary, return_intermediates = True)
    out_j, inter_j = joint(x, mask = mask, rotary_pos_emb = rotary, return_intermediates = True)

    assert torch.allclose(out_j, out_ref, atol = 1e-6)
    assert torch.allclose(inter_j.cached_kv[0], inter_ref.cached_kv[0], atol = 1e-6)
    assert torch.allclose(inter_j.cached_kv[1], inter_ref.cached_kv[1], atol = 1e-6)

    out_ref.sum().backward()
    grad_ref = x_ref.grad.clone()
    attn.zero_grad()

    out_j.sum().backward()
    assert torch.allclose(x.grad, grad_ref, atol = 1e-6)


def test_single_modality_selection_leaves_other_modalities_untouched():
    torch.manual_seed(0)
    a0 = Attention(dim = 32, heads = 4, dim_head = 16, causal = True)
    a1 = Attention(dim = 32, heads = 4, dim_head = 16, causal = True)
    joint = joint_attention(a0, a1)

    x = torch.randn(2, 8, 32)
    ref = a1(x)
    out = joint(x, modality_types = 1)
    assert torch.allclose(out, ref, atol = 1e-6)

    joint.zero_grad()
    out.sum().backward()
    assert all(p.grad is None for p in a0.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in a1.parameters())


# 2. Multi-mode routing equivalence (spans vs 2D lens vs per-token vs RLE vs tuple vs ground truth)

@pytest.mark.parametrize('causal', [False, True])
def test_all_routing_modes_match_reference_and_grads(causal):
    torch.manual_seed(123)
    a0 = Attention(dim = 32, heads = 4, dim_head = 16, causal = causal, qk_rmsnorm = True)
    a1 = Attention(dim = 32, heads = 4, dim_head = 16, causal = causal, qk_rmsnorm = True)
    a2 = Attention(dim = 32, heads = 4, dim_head = 16, causal = causal, qk_rmsnorm = True)
    joint = joint_attention(a0, a1, a2)

    b = 3
    lens = (5, 7, 4, 6)
    types = (0, 1, 0, 2)
    n = sum(lens)

    x_base = torch.randn(b, n, 32)
    mask = torch.ones(b, n, dtype = torch.bool)
    mask[0, -2:] = False
    mask[2, -4:] = False
    rotary = RotaryEmbedding(16).forward_from_seq_len(n)

    # Ground truth reference
    x_ref = x_base.clone().requires_grad_(True)
    y_ref = _naive_reference_joint_attn((a0, a1, a2), x_ref, lens, types, mask = mask, rotary_pos_emb = rotary)
    y_ref.sum().backward()
    ref_x_grad = x_ref.grad.clone()
    ref_p_grads = {k: p.grad.clone() for k, p in joint.named_parameters() if p.grad is not None}

    token_types_1d = [t for l, t in zip(lens, types) for _ in range(l)]
    lens_2d = torch.tensor([list(lens)] * b)
    types_2d = torch.tensor([list(types)] * b)
    tok_2d = torch.tensor([token_types_1d] * b)

    call_variants = [
        # (name, call_fn)
        ('py_spans', lambda x: joint(x, mask = mask, rotary_pos_emb = rotary, modality_lens = lens, modality_types = types)),
        ('tensor_lens_2d', lambda x: joint(x, mask = mask, rotary_pos_emb = rotary, modality_lens = lens_2d, modality_types = types_2d)),
        ('tensor_lens_2d_py_types', lambda x: joint(x, mask = mask, rotary_pos_emb = rotary, modality_lens = lens_2d, modality_types = types)),
        ('tensor_tok_2d', lambda x: joint(x, mask = mask, rotary_pos_emb = rotary, modality_types = tok_2d)),
        ('tensor_tok_1d', lambda x: joint(x, mask = mask, rotary_pos_emb = rotary, modality_types = torch.tensor(token_types_1d))),
        ('py_tok_rle', lambda x: joint(x, mask = mask, rotary_pos_emb = rotary, modality_types = token_types_1d)),
        ('tuple_input', lambda x: torch.cat(joint(x.split(lens, dim = -2), mask = mask.split(lens, dim = -1), rotary_pos_emb = rotary, modality_types = types), dim = -2)),
    ]

    for name, fn in call_variants:
        joint.zero_grad()
        x_in = x_base.clone().requires_grad_(True)
        y = fn(x_in)
        assert torch.allclose(y, y_ref, atol = 1e-5), f'{name} output mismatch: max diff {(y - y_ref).abs().max()}'

        y.sum().backward()
        assert torch.allclose(x_in.grad, ref_x_grad, atol = 1e-5), f'{name} x.grad mismatch'
        for k, p in joint.named_parameters():
            if k in ref_p_grads:
                assert torch.allclose(p.grad, ref_p_grads[k], atol = 1e-5), f'{name} param {k} grad mismatch'


# 3. True ragged per-batch MoT with variable lengths, different orders, 0-len spans, trailing padding

@pytest.mark.parametrize('causal', [False, True])
def test_ragged_per_batch_mot_matches_per_sample_no_bleed(causal):
    torch.manual_seed(7)
    a0 = Attention(dim = 32, heads = 4, dim_head = 16, causal = causal, qk_rmsnorm = True)
    a1 = Attention(dim = 32, heads = 4, dim_head = 16, causal = causal, qk_rmsnorm = True)
    a2 = Attention(dim = 32, heads = 4, dim_head = 16, causal = causal, qk_rmsnorm = True)
    joint = joint_attention(a0, a1, a2)

    n_max = 18
    x = torch.randn(3, n_max, 32)
    rotary = RotaryEmbedding(16).forward_from_seq_len(n_max)

    # Batch 0: [text(4), img(6), text(3)] -> 13 valid, 5 trailing pad
    # Batch 1: [img(8), text(10)]         -> 18 valid, 0 trailing pad (different modality order!)
    # Batch 2: [text(7), audio(0), text(5)] -> 12 valid, 6 trailing pad (0-len span!)
    lens = torch.tensor([
        [4, 6, 3],
        [8, 10, 0],
        [7, 0, 5],
    ])
    types = torch.tensor([
        [0, 1, 0],
        [1, 0, 2],
        [0, 2, 0],
    ])

    y_batched = joint(x, rotary_pos_emb = rotary, modality_lens = lens, modality_types = types)

    # Compare each batch element against standalone unpadded run
    sample_specs = [
        (0, (4, 6, 3), (0, 1, 0)),
        (1, (8, 10), (1, 0)),
        (2, (7, 5), (0, 0)),
    ]
    for b_idx, s_lens, s_types in sample_specs:
        active = sum(s_lens)
        rot_s = (rotary[0][:, :active], rotary[1])
        y_single = joint(
            x[b_idx:b_idx + 1, :active],
            rotary_pos_emb = rot_s,
            modality_lens = s_lens,
            modality_types = s_types,
        )
        assert torch.allclose(y_batched[b_idx:b_idx + 1, :active], y_single, atol = 1e-5)
        if active < n_max:
            assert (y_batched[b_idx, active:] == 0).all(), 'trailing unassigned positions must be zeroed'

    # Modality 2 had 0 active tokens across all batch items -> zero grad / untouched
    joint.zero_grad()
    y_batched.sum().backward()
    assert all(p.grad is None for p in a2.parameters())
    assert any(p.grad is not None for p in a0.parameters())
    assert any(p.grad is not None for p in a1.parameters())


def test_spans_trailing_padding_zeroed_and_unattended():
    torch.manual_seed(9)
    a0 = Attention(dim = 32, heads = 4, dim_head = 16, causal = False)
    a1 = Attention(dim = 32, heads = 4, dim_head = 16, causal = False)
    joint = joint_attention(a0, a1)

    x = torch.randn(2, 16, 32)
    y_pad = joint(x, modality_lens = (4, 6))
    y_exact = joint(x[:, :10], modality_lens = (4, 6))

    assert torch.allclose(y_pad[:, :10], y_exact, atol = 1e-5)
    assert (y_pad[:, 10:] == 0).all()


# 4. Mixed causality (Transfusion / MoT-Diffusion) leakage / perturbation tests

@pytest.mark.parametrize('flash', [False, True])
def test_mixed_causality_perturbation_leakage(flash):
    torch.manual_seed(11)
    text_attn = Attention(dim = 32, heads = 4, dim_head = 16, causal = True, flash = flash)
    img_attn = Attention(dim = 32, heads = 4, dim_head = 16, causal = False, flash = flash)
    joint = joint_attention(text_attn, img_attn)
    assert joint.mixed_causal

    # [text1(3), img1(4), text2(2), img2(4)] -> indices 0..2, 3..6, 7..8, 9..12
    lens = (3, 4, 2, 4)
    types = (0, 1, 0, 1)
    x = torch.randn(2, sum(lens), 32)
    base = joint(x, modality_lens = lens, modality_types = types)

    def diff_when_perturbed(pos):
        xp = x.clone()
        xp[:, pos] += 5.0
        yp = joint(xp, modality_lens = lens, modality_types = types)
        return (yp - base).abs().amax(dim = (0, 2)) # (n,)

    # Perturb text1[2] (pos 2): cannot affect text1[0..1], CAN affect pos >= 2
    d = diff_when_perturbed(2)
    assert (d[:2] < 1e-6).all()
    assert (d[2:] > 1e-3).all()

    # Perturb img1[3] (pos 6): cannot affect text1[0..2], CAN affect img1[0..3] (bidir!), text2, img2
    d = diff_when_perturbed(6)
    assert (d[:3] < 1e-6).all()
    assert (d[3:7] > 1e-3).all()
    assert (d[7:] > 1e-3).all()

    # Perturb text2[0] (pos 7): cannot affect text1 or img1 (0..6)
    d = diff_when_perturbed(7)
    assert (d[:7] < 1e-6).all()
    assert (d[7:] > 1e-3).all()

    # Perturb img2[3] (pos 12): cannot affect text1, img1, text2 (0..8), CAN affect all of img2 (9..12)
    d = diff_when_perturbed(12)
    assert (d[:9] < 1e-6).all()
    assert (d[9:] > 1e-3).all()


def test_mixed_causality_back_to_back_bidirectional_spans_stay_isolated():
    torch.manual_seed(12)
    text_attn = Attention(dim = 32, heads = 4, dim_head = 16, causal = True)
    img_attn = Attention(dim = 32, heads = 4, dim_head = 16, causal = False)
    joint = joint_attention(text_attn, img_attn)

    x = torch.randn(2, 8, 32)
    base = joint(x, modality_lens = (4, 4), modality_types = (1, 1))

    # Perturbing image 2 (pos 4..7) must NOT leak into image 1 (pos 0..3)
    xp = x.clone()
    xp[:, 6] += 5.0
    yp = joint(xp, modality_lens = (4, 4), modality_types = (1, 1))
    assert (yp[:, :4] - base[:, :4]).abs().max() < 1e-6
    assert (yp[:, 4:] - base[:, 4:]).abs().min() > 1e-5

    # Explicit causal=False override makes all 8 tokens bidirectional
    base_bidir = joint(x, modality_lens = (4, 4), modality_types = (1, 1), causal = False)
    yp_bidir = joint(xp, modality_lens = (4, 4), modality_types = (1, 1), causal = False)
    assert (yp_bidir[:, :4] - base_bidir[:, :4]).abs().max() > 1e-3


def test_mixed_causality_ragged_different_orders_per_batch():
    torch.manual_seed(13)
    text_attn = Attention(dim = 32, heads = 4, dim_head = 16, causal = True)
    img_attn = Attention(dim = 32, heads = 4, dim_head = 16, causal = False)
    joint = joint_attention(text_attn, img_attn)

    # Batch 0: [text(4), img(4)]; Batch 1: [img(4), text(4)]
    x = torch.randn(2, 8, 32)
    lens = torch.tensor([[4, 4], [4, 4]])
    types = torch.tensor([[0, 1], [1, 0]])
    y = joint(x, modality_lens = lens, modality_types = types)

    y0 = joint(x[:1], modality_lens = (4, 4), modality_types = (0, 1))
    y1 = joint(x[1:], modality_lens = (4, 4), modality_types = (1, 0))
    assert torch.allclose(y[:1], y0, atol = 1e-5)
    assert torch.allclose(y[1:], y1, atol = 1e-5)


# 5. KV-cached autoregressive + multimodal block decoding

def test_kv_cache_mixed_causality_prefill_and_decode():
    torch.manual_seed(21)
    text_attn = Attention(dim = 32, heads = 4, dim_head = 16, causal = True, qk_rmsnorm = True)
    img_attn = Attention(dim = 32, heads = 4, dim_head = 16, causal = False, qk_rmsnorm = True)
    joint = joint_attention(text_attn, img_attn)
    rope = RotaryEmbedding(16)

    # Full sequence: [text(4), img(5), text(3), img(4)] = 16 tokens
    lens = (4, 5, 3, 4)
    types = (0, 1, 0, 1)
    x = torch.randn(2, 16, 32)
    rot_full = rope.forward_from_seq_len(16)

    y_full = joint(x, rotary_pos_emb = rot_full, modality_lens = lens, modality_types = types)

    # Prefill [text(4), img(5)]
    rot_prefill = (rot_full[0][:, :9], rot_full[1])
    y_pre, cache = joint(
        x[:, :9],
        rotary_pos_emb = rot_prefill,
        modality_lens = (4, 5),
        modality_types = (0, 1),
        return_intermediates = True,
    )
    assert torch.allclose(y_pre, y_full[:, :9], atol = 1e-5)

    # Autoregressive decode 3 text tokens one-by-one (modality_types = 0)
    text_outs = []
    for pos in range(9, 12):
        rot_step = (rot_full[0][:, :pos + 1], rot_full[1])
        yt, cache = joint(
            x[:, pos:pos + 1],
            rotary_pos_emb = rot_step,
            modality_types = 0,
            cache = cache,
            return_intermediates = True,
        )
        text_outs.append(yt)
    y_text_dec = torch.cat(text_outs, dim = -2)
    assert torch.allclose(y_text_dec, y_full[:, 9:12], atol = 1e-5)

    # Decode 4-token bidirectional image block (modality_types = 1)
    y_img_dec, cache = joint(
        x[:, 12:16],
        rotary_pos_emb = rot_full,
        modality_types = 1,
        cache = cache,
        return_intermediates = True,
    )
    assert torch.allclose(y_img_dec, y_full[:, 12:16], atol = 1e-5)


def test_kv_cache_heterogeneous_batch_single_token_decode():
    torch.manual_seed(22)
    a0 = Attention(dim = 32, heads = 4, dim_head = 16, causal = True)
    a1 = Attention(dim = 32, heads = 4, dim_head = 16, causal = True)
    joint = joint_attention(a0, a1)

    x = torch.randn(2, 6, 32)
    # Batch 0 ends with text (0), batch 1 ends with image (1)
    types = torch.tensor([
        [0, 0, 1, 1, 0, 0],
        [1, 0, 0, 1, 1, 1],
    ])
    y_full = joint(x, modality_types = types)

    _, cache = joint(x[:, :5], modality_types = types[:, :5], return_intermediates = True)
    # Pass 1D tensor of length b=2 when n=1 -> batch 0 uses mod 0, batch 1 uses mod 1!
    y_step = joint(x[:, 5:6], modality_types = torch.tensor([0, 1]), cache = cache)
    assert torch.allclose(y_step, y_full[:, 5:6], atol = 1e-5)


# 6. Heterogeneous dims (MMDiT / Pi0 style tuple inputs) & heterogeneous GQA kv_heads

def test_heterogeneous_dims_tuple_input():
    torch.manual_seed(31)
    text_attn = Attention(dim = 32, dim_out = 40, heads = 4, dim_head = 16, qk_rmsnorm = True)
    img_attn = Attention(dim = 48, dim_out = 64, heads = 4, dim_head = 16, qk_rmsnorm = True)
    joint = joint_attention(text_attn, img_attn)

    x_t = torch.randn(2, 10, 32, requires_grad = True)
    x_i = torch.randn(2, 16, 48, requires_grad = True)
    m_t = torch.ones(2, 10, dtype = torch.bool)
    m_t[0, 8:] = False

    out_t, out_i = joint((x_t, x_i), mask = (m_t, None))
    assert out_t.shape == (2, 10, 40)
    assert out_i.shape == (2, 16, 64)
    assert (out_t[0, 8:] == 0).all()

    (out_t.sum() + out_i.sum()).backward()
    assert x_t.grad is not None and x_i.grad is not None


def test_heterogeneous_kv_heads_gqa_mqa_mha():
    torch.manual_seed(32)
    a0 = Attention(dim = 32, heads = 8, kv_heads = 2, dim_head = 16, causal = True)
    a1 = Attention(dim = 32, heads = 8, kv_heads = 4, dim_head = 16, causal = True)
    a2 = Attention(dim = 32, heads = 8, one_kv_head = True, dim_head = 16, causal = True)
    joint = joint_attention(a0, a1, a2)
    assert joint.kv_heads == 4

    x = torch.randn(2, 12, 32)
    y_spans, inter = joint(x, modality_lens = (4, 4, 4), return_intermediates = True)
    y_ragged = joint(x, modality_lens = torch.tensor([[4, 4, 4], [4, 4, 4]]))
    assert torch.allclose(y_spans, y_ragged, atol = 1e-5)

    # Also test KV cache decode + value residual with heterogeneous kv_heads
    _, cache = joint(x[:, :10], modality_lens = (4, 4, 2), return_intermediates = True)
    y_dec = joint(x[:, 10:], modality_types = 2, cache = cache)
    assert torch.allclose(y_dec, y_spans[:, 10:], atol = 1e-5)

    y2 = joint(x, modality_lens = (4, 4, 4), value_residual = inter.values)
    assert y2.shape == x.shape
    y2.sum().backward()


# 7. Broad Attention feature matrix inside JointAttention

@pytest.mark.parametrize('routing_mode', ['spans', 'ragged'])
@pytest.mark.parametrize('attn_kwargs', [
    dict(qk_norm = True, qk_norm_dim_scale = True),
    dict(qk_rmsnorm = True, value_rmsnorm = True, silu_values = True),
    dict(gate_values = True, output_gate = True, gate_value_heads = True, head_scale = True, on_attn = True),
    dict(orthog_projected_values = True, orthog_projected_values_per_head = True, orthog_projected_values_learned_gate = True),
    dict(use_latent_q = True, dim_latent_q = 16, use_latent_kv = True, dim_latent_kv = 16, latent_rope_subheads = 2),
    dict(num_mem_kv = 3, qk_norm = True),
    dict(head_learned_sink = True),
    dict(head_learned_sink = True, head_learned_sink_input_dependent = True, head_learned_sink_add_gain = True),
    dict(pre_talking_heads = True, post_talking_heads = True),
    dict(data_dependent_alibi = True, causal = True),
    dict(data_dependent_alibi = True, data_dependent_alibi_per_row = True, causal = True),
    dict(use_rel_proj_pos_bias = True, rel_proj_max_dist = 32),
    dict(l2_distance = True),
    dict(hyperbolic = True, hyperbolic_learned_curvature = True),
    dict(learned_distance = True, use_rel_proj_pos_bias = True, rel_proj_max_dist = 32),
    dict(lucid = True, lucid_beta = True, causal = True),
    dict(laser = True),
    dict(cog_signed = True, softclamp_logits = True),
    dict(flash = True),
])
def test_attention_feature_matrix(routing_mode, attn_kwargs):
    torch.manual_seed(40)
    a0 = Attention(dim = 32, heads = 4, dim_head = 16, **attn_kwargs)
    a1 = Attention(dim = 32, heads = 4, dim_head = 16, **attn_kwargs)
    joint = joint_attention(a0, a1)

    x = torch.randn(2, 10, 32, requires_grad = True)
    if routing_mode == 'spans':
        out, inter = joint(x, modality_lens = (4, 6), return_intermediates = True)
    else:
        lens = torch.tensor([[4, 6], [5, 5]])
        out, inter = joint(x, modality_lens = lens, return_intermediates = True)

    assert out.shape == (2, 10, 32)
    assert not torch.isnan(out).any()
    out.sum().backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()

    # Verify ZERO dead/unused parameters in joint (especially shared attend params like talking heads / sinks / curvature)
    unused = [name for name, p in joint.named_parameters() if p.requires_grad and p.grad is None]
    assert len(unused) == 0, f'unused parameters found: {unused}'


def test_value_residual_and_learned_mix_stacked_layers():
    torch.manual_seed(41)
    layer1 = joint_attention(
        Attention(dim = 32, heads = 4, dim_head = 16, causal = True),
        Attention(dim = 32, heads = 4, dim_head = 16, causal = True),
    )
    layer2 = joint_attention(
        Attention(dim = 32, heads = 4, dim_head = 16, causal = True, learned_value_residual_mix = True),
        Attention(dim = 32, heads = 4, dim_head = 16, causal = True, learned_value_residual_mix = True),
    )

    x = torch.randn(2, 10, 32)
    h1, inter1 = layer1(x, modality_lens = (4, 6), return_intermediates = True)
    h2_spans = layer2(h1, modality_lens = (4, 6), value_residual = inter1.values)
    h2_ragged = layer2(h1, modality_lens = torch.tensor([[4, 6], [4, 6]]), value_residual = inter1.values)
    assert torch.allclose(h2_spans, h2_ragged, atol = 1e-5)
    h2_ragged.sum().backward()


def test_polar_qkvo_alibi_and_deltas():
    torch.manual_seed(42)
    x = torch.randn(2, 10, 32)

    # PoPE
    j_pope = joint_attention(
        Attention(dim = 32, heads = 4, dim_head = 16, num_mem_kv = 2),
        Attention(dim = 32, heads = 4, dim_head = 16, num_mem_kv = 2),
    )
    polar = PolarEmbedding(16, 4)(torch.arange(10))
    y_pope = j_pope(x, polar_pos_emb = polar, modality_lens = (4, 6))
    assert y_pope.shape == (2, 10, 32)

    # RoPER (qkvo_rope)
    j_roper = joint_attention(
        Attention(dim = 32, heads = 4, dim_head = 16, qkvo_rope = True),
        Attention(dim = 32, heads = 4, dim_head = 16, qkvo_rope = True),
    )
    rotary = RotaryEmbedding(16).forward_from_seq_len(10)
    y_roper = j_roper(x, rotary_pos_emb = rotary, modality_lens = (4, 6))
    assert y_roper.shape == (2, 10, 32)

    # ALiBi + deltas + kv_input_residual + cond_scale_offset + additional_key_values
    j_base = joint_attention(
        Attention(dim = 32, heads = 4, dim_head = 16, causal = True),
        Attention(dim = 32, heads = 4, dim_head = 16, causal = True),
    )
    alibi = AlibiPositionalBias(heads = 4, total_heads = 4)
    qd = torch.randn(2, 10, 64)
    kd = torch.randn(2, 10, 64)
    vd = torch.randn(2, 10, 64)
    od = torch.randn(2, 10, 64)
    kv_res = torch.randn(2, 10, 32)
    cso = (
        (torch.randn(2, 10, 64), torch.randn(2, 10, 64)),
        (torch.randn(2, 10, 64), torch.randn(2, 10, 64)),
        (torch.randn(2, 10, 64), torch.randn(2, 10, 64)),
    )
    add_kv = (torch.randn(2, 4, 3, 16), torch.randn(2, 4, 3, 16))
    add_kv_mask = torch.ones(2, 3, dtype = torch.bool)

    y_spans = j_base(
        x, rel_pos = alibi,
        q_delta = qd, k_delta = kd, v_delta = vd, o_delta = od,
        kv_input_residual = kv_res, cond_scale_offset = cso,
        additional_key_values = add_kv, additional_key_value_mask = add_kv_mask,
        modality_lens = (4, 6),
    )
    y_ragged = j_base(
        x, rel_pos = alibi,
        q_delta = qd, k_delta = kd, v_delta = vd, o_delta = od,
        kv_input_residual = kv_res, cond_scale_offset = cso,
        additional_key_values = add_kv, additional_key_value_mask = add_kv_mask,
        modality_lens = torch.tensor([[4, 6], [4, 6]]),
    )
    assert torch.allclose(y_spans, y_ragged, atol = 1e-5)


def test_cross_attention_and_xl_mem_and_hybrid_and_utils():
    torch.manual_seed(43)
    # Multimodal cross-attention (with heterogeneous dims!)
    q0 = Attention(dim = 32, dim_context = 48, heads = 4, dim_head = 16)
    q1 = Attention(dim = 40, dim_context = 24, heads = 4, dim_head = 16)
    j_cross = joint_attention(q0, q1)

    y0, y1 = j_cross(
        (torch.randn(2, 5, 32), torch.randn(2, 7, 40)),
        context = (torch.randn(2, 6, 48), torch.randn(2, 4, 24)),
    )
    assert y0.shape == (2, 5, 32) and y1.shape == (2, 7, 40)

    # Single-tensor cross-attention with ragged modality_lens + context_modality_lens
    c0 = Attention(dim = 32, heads = 4, dim_head = 16)
    c1 = Attention(dim = 32, heads = 4, dim_head = 16)
    j_cross_same = joint_attention(c0, c1)
    y_cs = j_cross_same(
        torch.randn(2, 8, 32),
        context = torch.randn(2, 10, 32),
        modality_lens = torch.tensor([[3, 5], [4, 4]]),
        context_modality_lens = torch.tensor([[6, 4], [2, 8]]),
    )
    assert y_cs.shape == (2, 8, 32)

    # XL memory `mem` + cache
    m0 = Attention(dim = 32, heads = 4, dim_head = 16, causal = True)
    m1 = Attention(dim = 32, heads = 4, dim_head = 16, causal = True)
    j_mem = joint_attention(m0, m1)
    x = torch.randn(2, 8, 32)
    mem = torch.randn(2, 4, 32)
    y_m, inter_m = j_mem(
        x, mem = mem,
        modality_lens = (3, 5),
        mem_modality_lens = (2, 2),
        return_intermediates = True,
    )
    assert y_m.shape == (2, 8, 32)
    assert inter_m.cached_kv[0].shape[-2] == 8

    # qk_clip_ and muon_parameters
    j_mem.qk_clip_(inter_m, tau = 10.0)
    muon_params = list(j_mem.muon_parameters())
    assert len(muon_params) == 4  # to_v + to_out for both modalities

    # hybrid_module works in spans mode, raises cleanly in ragged mode
    hybrid = nn.Linear(32, 64, bias = False)
    h0 = Attention(dim = 32, heads = 4, dim_head = 16, hybrid_module = hybrid, hybrid_fold_axial_dim = 1)
    h1 = Attention(dim = 32, heads = 4, dim_head = 16, hybrid_module = hybrid, hybrid_fold_axial_dim = 1)
    j_hyb = joint_attention(h0, h1)
    y_hyb = j_hyb(torch.randn(2, 10, 32), modality_lens = (4, 6))
    assert y_hyb.shape == (2, 10, 32)
    with pytest.raises(AssertionError, match = 'hybrid_module'):
        j_hyb(torch.randn(2, 10, 32), modality_lens = torch.tensor([[4, 6], [5, 5]]))


def test_res_heads_and_diff_residuals():
    torch.manual_seed(44)
    a0 = Attention(dim = 32, heads = 4, dim_head = 16, res_heads = 2, qkv_receive_diff_residuals = True)
    a1 = Attention(dim = 32, heads = 4, dim_head = 16, res_heads = 2, qkv_receive_diff_residuals = True)
    joint = joint_attention(a0, a1)

    x = torch.randn(3, 2, 2, 10, 32) # (qkv=3, res_heads=2, b=2, n=10, d=32)
    y_spans = joint(x, modality_lens = (4, 6))
    y_ragged = joint(x, modality_lens = torch.tensor([[4, 6], [4, 6]]))
    assert y_spans.shape == (2, 10, 32)
    assert torch.allclose(y_spans, y_ragged, atol = 1e-5)


# 8. Double backward, AMP bf16 autocast, and MPS

def test_double_backward_and_bf16_autocast():
    torch.manual_seed(50)
    a0 = Attention(dim = 32, heads = 4, dim_head = 16, qk_rmsnorm = True)
    a1 = Attention(dim = 32, heads = 4, dim_head = 16, qk_rmsnorm = True)
    joint = joint_attention(a0, a1)

    x = torch.randn(2, 10, 32, requires_grad = True)
    lens = torch.tensor([[4, 6], [3, 7]])
    y = joint(x, modality_lens = lens)
    grad_x = torch.autograd.grad(y.pow(2).sum(), x, create_graph = True)[0]
    gp_loss = grad_x.pow(2).sum()
    gp_loss.backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()

    # CPU bfloat16 autocast (verifies lazy buffer dtype allocation in ragged scatter!)
    with torch.amp.autocast('cpu', dtype = torch.bfloat16):
        y_bf16 = joint(torch.randn(2, 10, 32), modality_lens = lens)
    assert y_bf16.shape == (2, 10, 32) and not torch.isnan(y_bf16).any()


def _fused_device() -> torch.device | None:
    if torch.cuda.is_available() and is_triton_flash_available():
        return torch.device('cuda')
    if is_mps_flash_available():
        return torch.device('mps')
    return None

FUSED_DEVICE = _fused_device()


@pytest.mark.skipif(FUSED_DEVICE is None, reason = 'No fused MPS or Triton CUDA backend available')
@pytest.mark.parametrize('flash', [False, True])
def test_accel_joint_attention_spans_ragged_and_mixed_causal(flash):
    torch.manual_seed(51)
    device = FUSED_DEVICE
    a0 = Attention(dim = 32, heads = 4, dim_head = 16, causal = True, qk_rmsnorm = True, flash = flash).to(device)
    a1 = Attention(dim = 32, heads = 4, dim_head = 16, causal = False, qk_rmsnorm = True, flash = flash).to(device)
    joint = joint_attention(a0, a1)

    x = torch.randn(2, 12, 32, device = device, requires_grad = True)
    rotary = RotaryEmbedding(16).to(device).forward_from_seq_len(12)
    lens_t = torch.tensor([[4, 4, 4], [5, 3, 4]], device = device)
    types_t = torch.tensor([[0, 1, 0], [0, 1, 0]], device = device)

    y = joint(x, rotary_pos_emb = rotary, modality_lens = lens_t, modality_types = types_t)
    assert y.device.type == device.type and not torch.isnan(y).any()
    y.sum().backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()


# 9. Compatibility & input validation error checks

def test_validation_errors():
    with pytest.raises(AssertionError):
        joint_attention()

    with pytest.raises(AssertionError):
        joint_attention(nn.Linear(16, 16))

    # Mismatched heads / dim_head / attend scale / attend type
    with pytest.raises(AssertionError, match = 'heads'):
        joint_attention(Attention(32, heads = 4, dim_head = 16), Attention(32, heads = 8, dim_head = 16))

    with pytest.raises(AssertionError, match = 'dim_head'):
        joint_attention(Attention(32, heads = 4, dim_head = 16), Attention(32, heads = 4, dim_head = 32))

    with pytest.raises(AssertionError, match = 'scales'):
        joint_attention(Attention(32, heads = 4, dim_head = 16, qk_norm = True), Attention(32, heads = 4, dim_head = 16, qk_norm = False))

    with pytest.raises(AssertionError, match = 'attend class'):
        joint_attention(Attention(32, heads = 4, dim_head = 16, hyperbolic = True), Attention(32, heads = 4, dim_head = 16))

    # Missing modality_lens/types for multi-modality single tensor
    joint = joint_attention(Attention(32, heads = 4, dim_head = 16), Attention(32, heads = 4, dim_head = 16))
    with pytest.raises(AssertionError):
        joint(torch.randn(2, 8, 32))

    # Span count mismatch without modality_types
    with pytest.raises(AssertionError, match = 'modality_types'):
        joint(torch.randn(2, 9, 32), modality_lens = (3, 3, 3))

    # Sum of lens > seq_len
    with pytest.raises(AssertionError, match = 'exceeds'):
        joint(torch.randn(2, 8, 32), modality_lens = (5, 5))

    # Out-of-range modality type
    with pytest.raises(AssertionError):
        joint(torch.randn(2, 8, 32), modality_lens = (4, 4), modality_types = (0, 2))

    # Mismatched dim_out when returning a single tensor
    j_diff_out = joint_attention(
        Attention(32, dim_out = 32, heads = 4, dim_head = 16),
        Attention(32, dim_out = 48, heads = 4, dim_head = 16),
    )
    with pytest.raises(AssertionError, match = 'dim_out'):
        j_diff_out(torch.randn(2, 8, 32), modality_lens = (4, 4))


# 10. End-to-end mini Mixture-of-Transformers (MoT) training smoke test

def test_end_to_end_mot_block_training():
    torch.manual_seed(99)

    class MoTBlock(nn.Module):
        def __init__(self, dim, num_modalities, heads = 4, dim_head = 16):
            super().__init__()
            self.attn_norms = nn.ModuleList([RMSNorm(dim) for _ in range(num_modalities)])
            self.ff_norms = nn.ModuleList([RMSNorm(dim) for _ in range(num_modalities)])
            self.attn = joint_attention(
                Attention(dim = dim, heads = heads, dim_head = dim_head, causal = True, qk_rmsnorm = True),
                Attention(dim = dim, heads = heads, dim_head = dim_head, causal = False, qk_rmsnorm = True),
            )
            self.ffs = nn.ModuleList([FeedForward(dim) for _ in range(num_modalities)])

        def _route_pointwise(self, x, fns, token_types):
            out = torch.zeros_like(x)
            for m, fn in enumerate(fns):
                mask = token_types == m
                if mask.any():
                    out[mask] = fn(x[mask])
            return out

        def forward(self, x, modality_lens, modality_types, token_types, rotary_pos_emb):
            h = self._route_pointwise(x, self.attn_norms, token_types)
            x = x + self.attn(
                h,
                rotary_pos_emb = rotary_pos_emb,
                modality_lens = modality_lens,
                modality_types = modality_types,
            )
            h = self._route_pointwise(x, self.ff_norms, token_types)
            x = x + self._route_pointwise(h, self.ffs, token_types)
            return x

    dim = 32
    block = MoTBlock(dim, num_modalities = 2)
    rope = RotaryEmbedding(16)
    opt = torch.optim.AdamW(block.parameters(), lr = 3e-3)

    x = torch.randn(4, 12, dim)
    target = torch.randn(4, 12, dim)
    lens = torch.tensor([[3, 5, 4], [4, 4, 4], [2, 6, 4], [5, 3, 4]])
    types = torch.tensor([[0, 1, 0]] * 4)
    # derive per-token types for norms/FFNs
    tok_types = torch.stack([
        torch.cat([torch.full((int(l),), int(t), dtype = torch.long) for l, t in zip(rl, rt)])
        for rl, rt in zip(lens, types)
    ])
    rotary = rope.forward_from_seq_len(12)

    losses = []
    for _ in range(8):
        opt.zero_grad()
        y = block(x, lens, types, tok_types, rotary)
        loss = (y - target).pow(2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]


def test_empty_batch_item_and_all_empty_and_mla_lucid_kv_cache():
    torch.manual_seed(101)
    # Batch 0 has zero active tokens, batch 1 has [4, 4] active tokens
    a0 = Attention(dim = 32, heads = 4, dim_head = 16, causal = False)
    a1 = Attention(dim = 32, heads = 4, dim_head = 16, causal = False)
    joint = joint_attention(a0, a1)

    x = torch.randn(2, 8, 32, requires_grad = True)
    lens = torch.tensor([[0, 0], [4, 4]])
    y = joint(x, modality_lens = lens)
    assert (y[0] == 0).all()
    assert not torch.isnan(y).any()
    y.sum().backward()
    assert not torch.isnan(x.grad).any()
    assert (x.grad[0] == 0).all()

    # All-empty batch returns clean zeros without crashing
    y_empty, inter_empty = joint(torch.randn(2, 8, 32), modality_lens = (0, 0), return_intermediates = True)
    assert y_empty.shape == (2, 8, 32) and (y_empty == 0).all()

    # MLA + decoupled RoPE + KV cache matches full forward
    m0 = Attention(dim = 32, heads = 4, dim_head = 16, causal = True, use_latent_kv = True, dim_latent_kv = 16, latent_rope_subheads = 2)
    m1 = Attention(dim = 32, heads = 4, dim_head = 16, causal = True, use_latent_kv = True, dim_latent_kv = 16, latent_rope_subheads = 2)
    j_mla = joint_attention(m0, m1)
    rope = RotaryEmbedding(16)
    x_mla = torch.randn(2, 10, 32)
    rot = rope.forward_from_seq_len(10)
    y_mla_full = j_mla(x_mla, rotary_pos_emb = rot, modality_lens = (4, 4, 2), modality_types = (0, 1, 0))
    _, cache = j_mla(x_mla[:, :8], rotary_pos_emb = (rot[0][:, :8], rot[1]), modality_lens = (4, 4), modality_types = (0, 1), return_intermediates = True)
    y_mla_dec = j_mla(x_mla[:, 8:], rotary_pos_emb = rot, modality_types = 0, cache = cache)
    assert torch.allclose(y_mla_dec, y_mla_full[:, 8:], atol = 1e-5)

    # LUCID + lucid_beta + KV cache matches full forward
    l0 = Attention(dim = 32, heads = 4, dim_head = 16, causal = True, lucid = True, lucid_beta = True)
    l1 = Attention(dim = 32, heads = 4, dim_head = 16, causal = True, lucid = True, lucid_beta = True)
    j_lucid = joint_attention(l0, l1)
    x_l = torch.randn(2, 10, 32)
    y_l_full = j_lucid(x_l, rotary_pos_emb = rot, modality_lens = (4, 4, 2), modality_types = (0, 1, 0))
    _, l_cache = j_lucid(x_l[:, :8], rotary_pos_emb = (rot[0][:, :8], rot[1]), modality_lens = (4, 4), modality_types = (0, 1), return_intermediates = True)
    y_l_dec = j_lucid(x_l[:, 8:], rotary_pos_emb = rot, modality_types = 0, cache = l_cache, cache_pos = 8)
    assert torch.allclose(y_l_dec, y_l_full[:, 8:], atol = 1e-4)


# ---------------------------------------------------------------------------
# Phase 2: Two-Lane Intra/Inter Modality Relative Positions & Fused Enforcement
# ---------------------------------------------------------------------------

def _naive_dual_rotary_joint_ref(
    joint: JointAttention,
    x: torch.Tensor,
    span_shapes: tuple[tuple[int, ...], ...],
    span_types: tuple[int, ...],
    *,
    mask: torch.Tensor | None = None,
    inter_pos_mode: str = 'collapsed',
):
    """Independent ground-truth O(N^2) two-lane reference using explicit torch.where(same_span, intra, inter)."""
    b, n, _ = x.shape
    device = x.device
    span_lens = tuple(math.prod(s) for s in span_shapes)
    chunks = x.split(span_lens, dim = -2)

    qs, ks, vs = [], [], []
    intra_list, inter_pos_list, span_id_list, is_causal_list = [], [], [], []
    cur_inter = 0

    for sid, (chunk, gshape, m) in enumerate(zip(chunks, span_shapes, span_types)):
        a = joint.attns[m]
        q = a.split_q_heads(a.to_q(chunk))
        k = a.split_k_heads(a.to_k(chunk))
        v = a.split_v_heads(a.to_v(chunk))
        if a.kv_heads < joint.kv_heads:
            r = joint.kv_heads // a.kv_heads
            k = repeat(k, 'b h n d -> b (r h) n d', r = r)
            v = repeat(v, 'b h n d -> b (r h) n d', r = r)
        qs.append(q)
        ks.append(k)
        vs.append(v)

        l = math.prod(gshape)
        pos_dim = joint.modality_pos_dims[m]
        if pos_dim == 0:
            f_intra = torch.zeros((1, l, joint.rotary_emb_dim), dtype = torch.float32, device = device)
        elif pos_dim == 1:
            t = torch.arange(l, device = device, dtype = torch.float32)
            if joint.intra_rotary_centered and not a.causal and l > 0:
                t = t - (l - 1) * 0.5
            f_intra, _ = joint.intra_rotary_embs[m](t)
        else:
            f_intra, _ = joint.intra_rotary_embs[m].forward_from_grid_shape(gshape, centered = joint.intra_rotary_centered)
        if f_intra.shape[-1] < joint.rotary_emb_dim:
            f_intra = torch.nn.functional.pad(f_intra, (0, joint.rotary_emb_dim - f_intra.shape[-1]))
        intra_list.append(f_intra)

        advances = a.causal if inter_pos_mode == 'collapsed' else (inter_pos_mode == 'token')
        if advances:
            inter_pos_list.append(torch.arange(l, device = device, dtype = torch.float32) + float(cur_inter))
            cur_inter += l
        else:
            inter_pos_list.append(torch.full((l,), float(cur_inter), device = device, dtype = torch.float32))
            cur_inter += 1

        span_id_list.append(torch.full((l,), sid, device = device, dtype = torch.long))
        is_causal_list.append(torch.full((l,), a.causal, device = device, dtype = torch.bool))

    q = torch.cat(qs, dim = -2)
    k = torch.cat(ks, dim = -2)
    v = torch.cat(vs, dim = -2)

    q_intra_f = torch.cat(intra_list, dim = -2)
    q_inter_f, _ = joint.inter_rotary_emb(torch.cat(inter_pos_list, dim = -1))
    if q_inter_f.shape[-1] < joint.rotary_emb_dim:
        q_inter_f = torch.nn.functional.pad(q_inter_f, (0, joint.rotary_emb_dim - q_inter_f.shape[-1]))
    q_span = torch.cat(span_id_list, dim = -1)
    is_causal_tok = torch.cat(is_causal_list, dim = -1)

    # Prepend mem_kv if present (prefix_kv: span_id = -1, unrotated)
    mem_kv = joint._collect_mem_kv(b)
    num_prefix = 0
    if mem_kv is not None:
        mk, mv = mem_kv
        num_prefix = mk.shape[-2]
        k = torch.cat((mk, k), dim = -2)
        v = torch.cat((mv, v), dim = -2)
        k_span = torch.cat((torch.full((num_prefix,), -1, device = device, dtype = torch.long), q_span))
    else:
        k_span = q_span

    # GQA expand (x-transformers (r kvh) layout)
    h = joint.heads
    if joint.kv_heads < h:
        r = h // joint.kv_heads
        k = repeat(k, 'b h n d -> b (r h) n d', r = r)
        v = repeat(v, 'b h n d -> b (r h) n d', r = r)

    q_intra = apply_rotary_pos_emb(q, q_intra_f)
    q_inter = apply_rotary_pos_emb(q, q_inter_f)
    if num_prefix > 0:
        k_pre, k_seq = k[:, :, :num_prefix], k[:, :, num_prefix:]
        k_intra = torch.cat((k_pre, apply_rotary_pos_emb(k_seq, q_intra_f)), dim = -2)
        k_inter = torch.cat((k_pre, apply_rotary_pos_emb(k_seq, q_inter_f)), dim = -2)
    else:
        k_intra = apply_rotary_pos_emb(k, q_intra_f)
        k_inter = apply_rotary_pos_emb(k, q_inter_f)

    scale = q.shape[-1] ** -0.5
    sim_intra = einsum(q_intra.float(), k_intra.float(), 'b h i d, b h j d -> b h i j') * scale
    sim_inter = einsum(q_inter.float(), k_inter.float(), 'b h i d, b h j d -> b h i j') * scale
    same_span = einx.equal('i, j -> 1 1 i j', q_span, k_span) & rearrange(q_span >= 0, 'i -> 1 1 i 1')
    sim = torch.where(same_span, sim_intra, sim_inter)

    if joint.all_causal:
        causal_allow = torch.ones((n, n), device = device, dtype = torch.bool).tril()
        if num_prefix > 0:
            causal_allow = torch.nn.functional.pad(causal_allow, (num_prefix, 0), value = True)
        sim = sim.masked_fill(rearrange(~causal_allow, 'i j -> 1 1 i j'), float('-inf'))
    elif joint.mixed_causal:
        causal_allow = torch.ones((n, n), device = device, dtype = torch.bool).tril()
        same_q = einx.equal('i, j -> i j', q_span, q_span) & rearrange(q_span >= 0, 'i -> i 1')
        allow = causal_allow | (same_q & rearrange(~is_causal_tok, 'i -> i 1'))
        if num_prefix > 0:
            allow = torch.nn.functional.pad(allow, (num_prefix, 0), value = True)
        sim = sim.masked_fill(rearrange(~allow, 'i j -> 1 1 i j'), float('-inf'))

    if mask is not None:
        km = torch.nn.functional.pad(mask, (num_prefix, 0), value = True) if num_prefix > 0 else mask
        sim = sim.masked_fill(rearrange(~km, 'b j -> b 1 1 j'), float('-inf'))

    attn = sim.softmax(dim = -1).to(v.dtype)
    out = einsum(attn, v, 'b h i j, b h j d -> b h i d')

    out_chunks = out.split(span_lens, dim = -2)
    y_parts = []
    for oc, m in zip(out_chunks, span_types):
        a = joint.attns[m]
        y_parts.append(a.to_out(a.merge_heads(oc)))
    y = torch.cat(y_parts, dim = -2)
    if mask is not None:
        y = einx.multiply('b n d, b n -> b n d', y, mask)
    return y


def test_multi_axis_rotary_embedding():
    torch.manual_seed(0)

    # 1D backward compatibility
    r1 = RotaryEmbedding(32)
    f1, s1 = r1.forward_from_seq_len(10)
    assert f1.shape == (1, 10, 32) and s1 == 1.

    # 2D & 3D shift invariance: (R(p1) q) . (R(p2) k) == (R(p1 + d) q) . (R(p2 + d) k)
    for num_axes, axis_dims, interleaved in [
        (2, None, True),
        (2, None, False),
        (2, (12, 20), True),
        (3, None, True),
        (3, (8, 12, 12), False),
    ]:
        rot = RotaryEmbedding(32, num_axes = num_axes, axis_dims = axis_dims, interleaved = interleaved)
        q = torch.randn(1, 4, 12, 32)
        k = torch.randn(1, 4, 12, 32)
        coords = torch.randint(-5, 10, (1, 12, num_axes)).float()
        shift = torch.tensor([[3.5] * num_axes])

        f_base, _ = rot(coords)
        f_shift, _ = rot(coords + shift)
        assert f_base.shape == (1, 12, rot.rot_dim)

        sim_base = torch.einsum(
            'b h i d, b h j d -> b h i j',
            apply_rotary_pos_emb(q, f_base),
            apply_rotary_pos_emb(k, f_base),
        )
        sim_shift = torch.einsum(
            'b h i d, b h j d -> b h i j',
            apply_rotary_pos_emb(q, f_shift),
            apply_rotary_pos_emb(k, f_shift),
        )
        assert torch.allclose(sim_base, sim_shift, atol = 1e-5)

    # forward_from_grid_shape centered vs uncentered have identical relative dot products
    rot2d = RotaryEmbedding(32, num_axes = 2)
    f_raw, _ = rot2d.forward_from_grid_shape((4, 5), centered = False)
    f_cen, _ = rot2d.forward_from_grid_shape((4, 5), centered = True)
    assert f_raw.shape == (1, 20, 32)
    q = torch.randn(1, 2, 20, 32)
    k = torch.randn(1, 2, 20, 32)
    s_raw = torch.einsum('b h i d, b h j d -> b h i j', apply_rotary_pos_emb(q, f_raw), apply_rotary_pos_emb(k, f_raw))
    s_cen = torch.einsum('b h i d, b h j d -> b h i j', apply_rotary_pos_emb(q, f_cen), apply_rotary_pos_emb(k, f_cen))
    assert torch.allclose(s_raw, s_cen, atol = 1e-5)


def test_dual_rotary_enforces_fused_only():
    # 1. Init-time enforcement: flash = False rejected when modality_pos_dims is enabled
    with pytest.raises(AssertionError, match = 'flash = True'):
        joint_attention(
            Attention(dim = 32, heads = 4, dim_head = 16, flash = False),
            Attention(dim = 32, heads = 4, dim_head = 16, flash = False),
            modality_pos_dims = (1, 2),
        )

    # 2. Talking heads rejected with dual rotary
    with pytest.raises(AssertionError, match = 'talking heads'):
        joint_attention(
            Attention(dim = 32, heads = 4, dim_head = 16, flash = True, pre_talking_heads = True),
            Attention(dim = 32, heads = 4, dim_head = 16, flash = True, pre_talking_heads = True),
            modality_pos_dims = (1, 2),
        )

    # 3. Runtime enforcement on CPU (no fused backend): refuses unfused fallback
    joint_cpu = joint_attention(
        Attention(dim = 32, heads = 4, dim_head = 16, causal = True, flash = True),
        Attention(dim = 32, heads = 4, dim_head = 16, causal = False, flash = True),
        modality_pos_dims = (1, 2),
    )
    with pytest.raises(RuntimeError, match = 'fused'):
        joint_cpu(torch.randn(1, 20, 32), modality_lens = (4, (4, 4)))

    # 4. Explicit intra/inter rotary on flash = False refuses unfused fallback
    joint_unfused = joint_attention(
        Attention(dim = 32, heads = 4, dim_head = 16, flash = False),
        Attention(dim = 32, heads = 4, dim_head = 16, flash = False),
    )
    r = RotaryEmbedding(16)
    f = r.forward_from_seq_len(12)
    with pytest.raises(RuntimeError, match = 'fused'):
        joint_unfused(torch.randn(1, 12, 32), modality_lens = (4, 8), intra_rotary_pos_emb = f, inter_rotary_pos_emb = f)

    # 5. Standalone Attend / Attention with dual_rotary_pos_emb refuses unfused fallback
    span = torch.zeros(1, 8, dtype = torch.int32)
    f8 = r.forward_from_seq_len(8)
    dual = DualRotaryPosEmb(f8, f8, f8, f8, span, span)
    with pytest.raises(RuntimeError, match = 'flash = True'):
        Attend(flash = False)(torch.randn(1, 2, 8, 16), torch.randn(1, 2, 8, 16), torch.randn(1, 2, 8, 16), dual_rotary_pos_emb = dual)
    with pytest.raises(RuntimeError, match = 'fused'):
        Attention(dim = 32, heads = 2, dim_head = 16, flash = False)(torch.randn(1, 8, 32), dual_rotary_pos_emb = dual)

    # 6. On MPS, passing attn_bias (unsupported by fused MPS flash) refuses unfused fallback
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        joint_mps = joint_cpu.to('mps')
        with pytest.raises(RuntimeError, match = 'fused'):
            joint_mps(
                torch.randn(1, 20, 32, device = 'mps'),
                modality_lens = (4, (4, 4)),
                attn_bias = torch.zeros(1, 4, 20, 20, device = 'mps'),
            )


@pytest.mark.skipif(FUSED_DEVICE is None, reason = 'No fused MPS or Triton CUDA backend available')
@pytest.mark.parametrize('dim_head,rot_dim', [(64, 64), (32, 24)])
def test_fused_dual_rotary_exact_fwd_bwd_reference(dim_head, rot_dim):
    torch.manual_seed(202)
    device = FUSED_DEVICE
    dim = 64

    # 4 modalities: 1D causal text, 2D non-causal image, 3D non-causal video, 0D NoPE registers
    # with heterogeneous kv_heads and num_mem_kv prefix tokens
    a_text = Attention(dim = dim, heads = 4, kv_heads = 2, dim_head = dim_head, causal = True, flash = True, num_mem_kv = 1).to(device)
    a_img  = Attention(dim = dim, heads = 4, kv_heads = 4, dim_head = dim_head, causal = False, flash = True, num_mem_kv = 1).to(device)
    a_vid  = Attention(dim = dim, heads = 4, kv_heads = 2, dim_head = dim_head, causal = False, flash = True).to(device)
    a_reg  = Attention(dim = dim, heads = 4, kv_heads = 1, dim_head = dim_head, causal = False, flash = True).to(device)

    joint = joint_attention(
        a_text, a_img, a_vid, a_reg,
        modality_pos_dims = (1, 2, 3, 0),
        rotary_emb_dim = rot_dim,
        inter_pos_mode = 'collapsed',
    )

    # Spans straddling Metal tile boundaries: 11 + 36 + 9 + 24 + 5 = 85 tokens
    span_shapes = ((11,), (6, 6), (9,), (2, 3, 4), (5,))
    span_types = (0, 1, 0, 2, 3)
    modality_lens = (11, (6, 6), 9, (2, 3, 4), 5)
    seq_len = sum(math.prod(s) for s in span_shapes)

    x_base = torch.randn(2, seq_len, dim, device = device)
    mask = torch.ones(2, seq_len, dtype = torch.bool, device = device)
    mask[0, -2:] = False
    grad_y = torch.randn(2, seq_len, dim, device = device)

    # Fused MPS forward + backward
    x_fused = x_base.clone().requires_grad_(True)
    y_fused = joint(x_fused, mask = mask, modality_lens = modality_lens, modality_types = span_types)
    (y_fused * grad_y).sum().backward()
    fused_param_grads = {name: p.grad.detach().clone() for name, p in joint.named_parameters() if p.grad is not None}
    fused_x_grad = x_fused.grad.detach().clone()
    joint.zero_grad()

    # Exact naive reference forward + backward
    x_ref = x_base.clone().requires_grad_(True)
    y_ref = _naive_dual_rotary_joint_ref(joint, x_ref, span_shapes, span_types, mask = mask, inter_pos_mode = 'collapsed')
    (y_ref * grad_y).sum().backward()

    assert torch.allclose(y_fused, y_ref, atol = 2e-4), f'max fwd err={(y_fused - y_ref).abs().max().item()}'
    assert torch.allclose(fused_x_grad, x_ref.grad, atol = 3e-4), f'max dx err={(fused_x_grad - x_ref.grad).abs().max().item()}'
    for name, p in joint.named_parameters():
        if p.grad is not None:
            assert torch.allclose(fused_param_grads[name], p.grad, atol = 5e-4), (
                f'param {name} grad mismatch: {(fused_param_grads[name] - p.grad).abs().max().item()}'
            )


@pytest.mark.skipif(FUSED_DEVICE is None, reason = 'No fused MPS or Triton CUDA backend available')
def test_fused_dual_rotary_zero_corner_bias_and_zero_spatial_bleed():
    """Falsification test: verifies collapsed inter-lane has zero raster/corner bias and zero cross-image 2D bleed."""
    torch.manual_seed(203)
    device = FUSED_DEVICE
    dim = 32

    a_text = Attention(dim = dim, heads = 4, dim_head = 16, causal = True, flash = True).to(device)
    a_img = Attention(dim = dim, heads = 4, dim_head = 16, causal = False, flash = True).to(device)
    joint = joint_attention(a_text, a_img, modality_pos_dims = (1, 2), inter_pos_mode = 'collapsed')

    # Check 1: Zero corner/raster bias for text attending to a 2D image
    # Swapping top-left (0,0) and bottom-right (3,3) patches in img1 must NOT change subsequent text outputs!
    x_text1 = torch.randn(1, 5, dim, device = device)
    x_img1 = torch.randn(1, 16, dim, device = device)
    x_text2 = torch.randn(1, 4, dim, device = device)

    x_img1_swapped = x_img1.clone()
    x_img1_swapped[:, 0], x_img1_swapped[:, 15] = x_img1[:, 15].clone(), x_img1[:, 0].clone()

    y_a = joint(torch.cat((x_text1, x_img1, x_text2), dim = -2), modality_lens = (5, (4, 4), 4), modality_types = (0, 1, 0))
    y_b = joint(torch.cat((x_text1, x_img1_swapped, x_text2), dim = -2), modality_lens = (5, (4, 4), 4), modality_types = (0, 1, 0))

    # Text2 output is strictly invariant to spatial permutation of img1 patches (zero corner bias!)
    assert torch.allclose(y_a[:, 21:], y_b[:, 21:], atol = 1e-5)
    # While img1's own internal representation DOES depend on 2D patch positions (2D intra RoPE is active!)
    y_a_img_swapped = y_a[:, 5:21].clone()
    y_a_img_swapped[:, 0], y_a_img_swapped[:, 15] = y_a[:, 20].clone(), y_a[:, 5].clone()
    assert not torch.allclose(y_a_img_swapped, y_b[:, 5:21], atol = 1e-3)

    # Check 2: Zero spatial bleed between two separate 2D images of the same modality
    x_img2 = torch.randn(1, 16, dim, device = device)
    z_a = joint(torch.cat((x_img1, x_img2), dim = -2), modality_lens = ((4, 4), (4, 4)), modality_types = (1, 1))
    z_b = joint(torch.cat((x_img1_swapped, x_img2), dim = -2), modality_lens = ((4, 4), (4, 4)), modality_types = (1, 1))

    # img2 attends to img1 ONLY through inter-lane (constant distance 1), never via 2D spatial coords!
    assert torch.allclose(z_a[:, 16:], z_b[:, 16:], atol = 1e-5)


@pytest.mark.skipif(FUSED_DEVICE is None, reason = 'No fused MPS or Triton CUDA backend available')
def test_fused_dual_rotary_ragged_nd_shapes_and_padding():
    torch.manual_seed(204)
    device = FUSED_DEVICE
    dim = 32

    a_text = Attention(dim = dim, heads = 4, dim_head = 16, causal = True, flash = True).to(device)
    a_img = Attention(dim = dim, heads = 4, dim_head = 16, causal = False, flash = True).to(device)
    joint = joint_attention(a_text, a_img, modality_pos_dims = (1, 2), inter_pos_mode = 'collapsed')

    # Batch 0: [text(5), img(2, 6)=12, text(3)] -> 20 tokens + 4 trailing pad
    # Batch 1: [text(3), img(4, 4)=16, text(5)] -> 24 tokens + 0 pad
    x = torch.randn(2, 24, dim, device = device, requires_grad = True)
    shapes = torch.tensor([
        [[5, 1], [2, 6], [3, 1]],
        [[3, 1], [4, 4], [5, 1]],
    ], device = device)
    types = (0, 1, 0)

    # Derive lens automatically from modality_shapes (modality_lens omitted)
    y_ragged = joint(x, modality_shapes = shapes, modality_types = types)
    assert (y_ragged[0, 20:] == 0).all()

    # Also verify passing explicit modality_lens alongside modality_shapes gives identical output
    lens = torch.tensor([[5, 12, 3], [3, 16, 5]], device = device)
    y_ragged_with_lens = joint(x.detach(), modality_lens = lens, modality_shapes = shapes, modality_types = types)
    assert torch.allclose(y_ragged, y_ragged_with_lens, atol = 1e-6)

    # Compare each batch item against uniform single-batch execution
    y0_ref = joint(x[:1, :20].detach(), modality_lens = (5, (2, 6), 3), modality_types = types)
    y1_ref = joint(x[1:, :24].detach(), modality_lens = (3, (4, 4), 5), modality_types = types)
    assert torch.allclose(y_ragged[:1, :20], y0_ref, atol = 1e-4)
    assert torch.allclose(y_ragged[1:, :24], y1_ref, atol = 1e-4)

    # Backward gradient check (including zero grad on trailing padding)
    grad_y = torch.randn_like(y_ragged)
    (y_ragged * grad_y).sum().backward()
    assert not torch.isnan(x.grad).any()
    assert (x.grad[0, 20:] == 0).all()

    x0 = x[:1, :20].detach().clone().requires_grad_(True)
    (joint(x0, modality_lens = (5, (2, 6), 3), modality_types = types) * grad_y[:1, :20]).sum().backward()
    assert torch.allclose(x.grad[:1, :20], x0.grad, atol = 2e-4)


@pytest.mark.skipif(FUSED_DEVICE is None, reason = 'No fused MPS or Triton CUDA backend available')
@pytest.mark.parametrize('inter_pos_mode', ['collapsed', 'span', 'token'])
def test_fused_dual_rotary_inter_pos_modes_and_tuple_cross_mem(inter_pos_mode):
    torch.manual_seed(205)
    device = FUSED_DEVICE

    # Homogeneous dim for inter_pos_mode reference parity
    a0 = Attention(dim = 32, heads = 4, dim_head = 16, causal = True, flash = True).to(device)
    a1 = Attention(dim = 32, heads = 4, dim_head = 16, causal = False, flash = True).to(device)
    joint = joint_attention(a0, a1, modality_pos_dims = (1, 2), inter_pos_mode = inter_pos_mode)

    x = torch.randn(2, 25, 32, device = device)
    y = joint(x, modality_lens = (5, (4, 4), 4), modality_types = (0, 1, 0))
    y_ref = _naive_dual_rotary_joint_ref(joint, x, ((5,), (4, 4), (4,)), (0, 1, 0), inter_pos_mode = inter_pos_mode)
    assert torch.allclose(y, y_ref, atol = 1e-4)

    if inter_pos_mode == 'collapsed':
        # Tuple x with heterogeneous feature dims + XL mem
        h0 = Attention(dim = 32, dim_out = 24, heads = 4, dim_head = 16, causal = False, flash = True).to(device)
        h1 = Attention(dim = 48, dim_out = 40, heads = 4, dim_head = 16, causal = False, flash = True).to(device)
        j_het = joint_attention(h0, h1, modality_pos_dims = (1, 2))
        x_t = torch.randn(2, 7, 32, device = device, requires_grad = True)
        x_i = torch.randn(2, 16, 48, device = device, requires_grad = True)
        mem = (torch.randn(2, 3, 32, device = device), torch.randn(2, 4, 48, device = device))
        y_t, y_i = j_het((x_t, x_i), mem = mem, modality_lens = (7, (4, 4)))
        assert y_t.shape == (2, 7, 24) and y_i.shape == (2, 16, 40)
        (y_t.sum() + y_i.sum()).backward()
        assert x_t.grad is not None and x_i.grad is not None

        # Cross-attention with dual rotary
        c0 = Attention(dim = 32, dim_context = 32, heads = 4, dim_head = 16, causal = False, flash = True).to(device)
        c1 = Attention(dim = 32, dim_context = 32, heads = 4, dim_head = 16, causal = False, flash = True).to(device)
        j_cross = joint_attention(c0, c1, modality_pos_dims = (1, 2))
        q_in = torch.randn(2, 10, 32, device = device, requires_grad = True)
        ctx_in = torch.randn(2, 22, 32, device = device, requires_grad = True)
        y_cross = j_cross(q_in, context = ctx_in, modality_types = 0, context_modality_lens = (6, (4, 4)))
        assert y_cross.shape == (2, 10, 32)
        y_cross.sum().backward()
        assert q_in.grad is not None and ctx_in.grad is not None


@pytest.mark.skipif(FUSED_DEVICE is None, reason = 'No fused MPS or Triton CUDA backend available')
def test_fused_dual_rotary_kv_cache_multimodal_generation():
    torch.manual_seed(206)
    device = FUSED_DEVICE
    dim = 32

    a_text = Attention(dim = dim, heads = 4, kv_heads = 2, dim_head = 16, causal = True, flash = True).to(device)
    a_img = Attention(dim = dim, heads = 4, kv_heads = 4, dim_head = 16, causal = False, flash = True).to(device)
    joint = joint_attention(a_text, a_img, modality_pos_dims = (1, 2), inter_pos_mode = 'collapsed')

    # Full sequence: [text(5), img1(4,4)=16, text(3), img2(3,4)=12, text(2)] -> 38 tokens
    x = torch.randn(2, 38, dim, device = device)
    y_full = joint(
        x,
        modality_lens = (5, (4, 4), 3, (3, 4), 2),
        modality_types = (0, 1, 0, 1, 0),
    )

    # Step 1: Prefill [text(5), img1(4,4)]
    y_pre, cache = joint(
        x[:, :21],
        modality_lens = (5, (4, 4)),
        modality_types = (0, 1),
        return_intermediates = True,
    )
    outs = [y_pre]

    # Step 2: Autoregressive text decode (3 tokens one-by-one; tok 0 starts span 2, tok 1 & 2 continue span 2!)
    for t in range(21, 24):
        yt, cache = joint(x[:, t:t + 1], modality_types = 0, cache = cache, return_intermediates = True)
        outs.append(yt)

    # Step 3: Generate a new 2D image block img2(3, 4) (12 tokens, fresh span 3!)
    y_img2, cache = joint(
        x[:, 24:36],
        modality_lens = ((3, 4),),
        modality_types = (1,),
        cache = cache,
        return_intermediates = True,
    )
    outs.append(y_img2)

    # Step 4: Decode 2 more text tokens after img2 (fresh span 4, continued on 2nd token!)
    for t in range(36, 38):
        yt, cache = joint(x[:, t:t + 1], modality_types = 0, cache = cache, return_intermediates = True)
        outs.append(yt)

    y_cached = torch.cat(outs, dim = -2)
    assert torch.allclose(y_cached, y_full, atol = 1e-4), f'max kv-cache err={(y_cached - y_full).abs().max().item()}'

    # Also verify fp16 & bf16 Metal shader paths + backward on MPS
    for dtype in (torch.float16, torch.bfloat16):
        j_low = joint_attention(
            Attention(dim = dim, heads = 4, kv_heads = 2, dim_head = 64, causal = True, flash = True).to(device = device, dtype = dtype),
            Attention(dim = dim, heads = 4, kv_heads = 4, dim_head = 64, causal = False, flash = True).to(device = device, dtype = dtype),
            modality_pos_dims = (1, 2),
        )
        x_low = torch.randn(2, 25, dim, device = device, dtype = dtype, requires_grad = True)
        y_low = j_low(x_low, modality_lens = (5, (4, 4), 4), modality_types = (0, 1, 0))
        assert y_low.dtype == dtype and torch.isfinite(y_low).all()
        y_low.sum().backward()
        assert torch.isfinite(x_low.grad).all()

    # Ragged b=2 KV-cache: batch 0 prefill [text(4), img(2,4)=8], batch 1 prefill [text(6), img(2,3)=6], then decode 2 text tokens
    x_rag = torch.randn(2, 14, dim, device = device)
    shapes_pre = torch.tensor([[[4, 1], [2, 4]], [[6, 1], [2, 3]]], device = device)
    y_pre_r, r_cache = joint(x_rag[:, :12], modality_shapes = shapes_pre, modality_types = (0, 1), return_intermediates = True)
    yt0, r_cache = joint(x_rag[:, 12:13], modality_types = 0, cache = r_cache, return_intermediates = True)
    yt1, r_cache = joint(x_rag[:, 13:14], modality_types = 0, cache = r_cache, return_intermediates = True)
    y_rag_cat = torch.cat((y_pre_r, yt0, yt1), dim = -2)

    y_r0 = joint(x_rag[:1], modality_lens = (4, (2, 4), 2), modality_types = (0, 1, 0))
    y_r1 = joint(x_rag[1:], modality_lens = (6, (2, 3), 2), modality_types = (0, 1, 0))
    assert torch.allclose(y_rag_cat[:1], y_r0, atol = 1e-4)
    assert torch.allclose(y_rag_cat[1:], y_r1, atol = 1e-4)


@pytest.mark.skipif(FUSED_DEVICE is None, reason = 'No fused MPS or Triton CUDA backend available')
def test_fused_dual_rotary_explicit_lanes_custom_embs_and_double_backward():
    torch.manual_seed(207)
    device = FUSED_DEVICE
    dim = 32

    # 1. Explicit power-user intra_rotary_pos_emb + inter_rotary_pos_emb without modality_pos_dims
    a0 = Attention(dim = dim, heads = 4, dim_head = 16, causal = True, flash = True).to(device)
    a1 = Attention(dim = dim, heads = 4, dim_head = 16, causal = False, flash = True).to(device)
    j_plain = joint_attention(a0, a1)

    r1 = RotaryEmbedding(16, num_axes = 1).to(device)
    r2 = RotaryEmbedding(16, num_axes = 2).to(device)
    f_t, _ = r1.forward_from_seq_len(6)
    f_i, _ = r2.forward_from_grid_shape((4, 4))
    intra = (torch.cat((f_t, f_i), dim = -2), 1.)
    inter_pos = torch.tensor([0., 1., 2., 3., 4., 5.] + [6.] * 16, device = device)
    inter = r1(inter_pos)

    x = torch.randn(2, 22, dim, device = device, requires_grad = True)
    y_explicit = j_plain(x, modality_lens = (6, 16), intra_rotary_pos_emb = intra, inter_rotary_pos_emb = inter)

    j_auto = joint_attention(a0, a1, modality_pos_dims = (1, 2), inter_pos_mode = 'collapsed')
    y_auto = j_auto(x.detach(), modality_lens = (6, (4, 4)))
    assert torch.allclose(y_explicit, y_auto, atol = 1e-5)

    # 2. Custom intra_rotary_embs with uneven axis_dims + double backward (create_graph=True)
    c0 = Attention(dim = dim, heads = 2, dim_head = 32, causal = True, flash = True).to(device)
    c1 = Attention(dim = dim, heads = 2, dim_head = 32, causal = False, flash = True).to(device)
    j_custom = joint_attention(
        c0, c1,
        intra_rotary_embs = (
            RotaryEmbedding(32, num_axes = 1, base = 50000.).to(device),
            RotaryEmbedding(32, axis_dims = (12, 20), base = 10000.).to(device),
        ),
        inter_rotary_emb = RotaryEmbedding(32, num_axes = 1, base = 100000.).to(device),
    )
    x2 = torch.randn(1, 20, dim, device = device, requires_grad = True)
    y2 = j_custom(x2, modality_lens = (4, (4, 4)))
    (g_x2,) = torch.autograd.grad(y2.pow(2).sum(), x2, create_graph = True)
    (h_x2,) = torch.autograd.grad(g_x2.pow(2).sum(), x2)
    assert torch.isfinite(h_x2).all() and h_x2.abs().sum() > 0


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_triton_flash_available()),
    reason = 'Triton CUDA backend not available',
)
@pytest.mark.parametrize('dim_qk,causal,l2_distance', [(64, False, False), (64, True, False), (48, False, True), (128, True, False)])
def test_cuda_triton_dual_rotary_direct_kernel_and_extras(dim_qk, causal, l2_distance):
    torch.manual_seed(208)
    device = torch.device('cuda')
    b, h, kvh, n, prefix = 2, 4, 2, 77, 3

    q = torch.randn(b, h, n, dim_qk, device = device, requires_grad = True)
    k = torch.randn(b, kvh, n + prefix, dim_qk, device = device, requires_grad = True)
    v = torch.randn(b, kvh, n + prefix, dim_qk, device = device, requires_grad = True)
    bias = torch.randn(b, h, n, n + prefix, device = device, requires_grad = True)
    sink = torch.randn(h, device = device, requires_grad = True)

    r1 = RotaryEmbedding(dim_qk, num_axes = 1).to(device)
    r2 = RotaryEmbedding(dim_qk, num_axes = 2).to(device)
    # Ragged 2-item batch straddling 32/64 Triton tile boundaries with -1 pad
    span_ids = torch.full((b, n), -1, dtype = torch.int32, device = device)
    span_ids[0, 0:15] = 0; span_ids[0, 15:51] = 1; span_ids[0, 51:73] = 2
    span_ids[1, 0:33] = 0; span_ids[1, 33:69] = 1; span_ids[1, 69:77] = 2

    f1, _ = r1.forward_from_seq_len(n)
    f2, _ = r2.forward_from_grid_shape((6, 6))
    intra = repeat(f1, '1 n d -> b n d', b = b).clone()
    intra[0, 15:51] = f2[0]
    intra[1, 33:69] = f2[0]
    inter_p = torch.arange(n, device = device, dtype = torch.float32)
    inter, _ = r1(inter_p)
    dual = DualRotaryPosEmb(intra, intra, inter, inter, span_ids, span_ids)

    out = triton_flash_attention(
        q, k, v,
        causal = causal,
        attn_bias = bias,
        sink_logits = sink,
        gqa_mod_layout = True,
        l2_distance = l2_distance,
        softclamp_value = 30.0,
        dual_rotary_pos_emb = dual,
        pos_emb_prefix_kv = prefix,
    )
    g_out = torch.randn_like(out)
    (out * g_out).sum().backward()
    gq, gk, gv, gb, gs = (t.grad.detach().clone() for t in (q, k, v, bias, sink))

    # Exact reference
    q_r, k_r, v_r, b_r, s_r = (t.detach().clone().requires_grad_(True) for t in (q, k, v, bias, sink))
    k_exp = repeat(k_r, 'b kvh n d -> b (r kvh) n d', r = h // kvh)
    v_exp = repeat(v_r, 'b kvh n d -> b (r kvh) n d', r = h // kvh)
    qi = apply_rotary_pos_emb(q_r, intra)
    qe = apply_rotary_pos_emb(q_r, inter)
    ki = torch.cat((k_exp[:, :, :prefix], apply_rotary_pos_emb(k_exp[:, :, prefix:], intra)), dim = -2)
    ke = torch.cat((k_exp[:, :, :prefix], apply_rotary_pos_emb(k_exp[:, :, prefix:], inter)), dim = -2)

    dot_i = einsum(qi, ki, 'b h i d, b h j d -> b h i j')
    dot_e = einsum(qe, ke, 'b h i d, b h j d -> b h i j')
    k_span = torch.nn.functional.pad(span_ids, (prefix, 0), value = -1)
    same = einx.equal('b i, b j -> b 1 i j', span_ids, k_span) & rearrange(span_ids >= 0, 'b i -> b 1 i 1')
    dot = torch.where(same, dot_i, dot_e)
    if l2_distance:
        raw = 2.0 * dot - reduce(q_r.square(), 'b h i d -> b h i 1', 'sum') - reduce(k_exp.square(), 'b h j d -> b h 1 j', 'sum')
    else:
        raw = dot
    sim = raw * (dim_qk ** -0.5) + b_r
    sim = torch.tanh(sim / 30.0) * 30.0
    if causal:
        cm = torch.ones((n, n + prefix), device = device, dtype = torch.bool).triu(prefix + 1)
        sim = sim.masked_fill(rearrange(cm, 'i j -> 1 1 i j'), float('-inf'))
    s_cat = torch.cat((repeat(s_r, 'h -> b h n 1', b = b, n = n), sim), dim = -1)
    p = s_cat.softmax(dim = -1)[..., 1:]
    out_ref = einsum(p, v_exp, 'b h i j, b h j d -> b h i d')
    (out_ref * g_out).sum().backward()

    assert torch.allclose(out, out_ref, atol = 2e-4), f'fwd err={(out - out_ref).abs().max().item()}'
    assert torch.allclose(gq, q_r.grad, atol = 3e-4), f'dq err={(gq - q_r.grad).abs().max().item()}'
    assert torch.allclose(gk, k_r.grad, atol = 3e-4), f'dk err={(gk - k_r.grad).abs().max().item()}'
    assert torch.allclose(gv, v_r.grad, atol = 3e-4), f'dv err={(gv - v_r.grad).abs().max().item()}'
    assert torch.allclose(gb, b_r.grad, atol = 3e-4), f'db err={(gb - b_r.grad).abs().max().item()}'
    assert torch.allclose(gs, s_r.grad, atol = 3e-4), f'ds err={(gs - s_r.grad).abs().max().item()}'


# ---------------------------------------------------------------------------
# Phase 3: JointFeedForward
# ---------------------------------------------------------------------------

def test_joint_feedforward_all_routing_modes_and_grads():
    torch.manual_seed(301)
    b, dim = 2, 32
    ff0 = FeedForward(dim, mult = 2, glu = True, swish = True)
    ff1 = FeedForward(dim, mult = 3, relu_squared = True)
    jff = joint_feedforward(ff0, ff1)

    assert isinstance(jff, JointFeedForward)
    assert jff.dim == dim and jff.dim_out == dim
    assert len(list(jff.muon_parameters())) == len(list(ff0.muon_parameters())) + len(list(ff1.muon_parameters()))

    # 1. Single modality fast path matches ff0 exactly and leaves ff1 untouched
    x_single = torch.randn(b, 8, dim, requires_grad = True)
    y_single = jff(x_single, modality_types = 0)
    y_ref_single = ff0(x_single.detach())
    assert torch.allclose(y_single, y_ref_single, atol = 1e-6)
    y_single.sum().backward()
    assert all(p.grad is not None for p in ff0.parameters())
    assert all(p.grad is None for p in ff1.parameters())
    jff.zero_grad()

    # 2. All routing modes match exact per-span ground truth forward & backward
    x_base = torch.randn(b, 13, dim)
    grad_y = torch.randn_like(x_base)
    span_lens, span_types = (4, 6, 3), (0, 1, 0)

    # Ground truth
    x_ref = x_base.clone().requires_grad_(True)
    chunks = x_ref.split(span_lens, dim = -2)
    y_ref = torch.cat((ff0(chunks[0]), ff1(chunks[1]), ff0(chunks[2])), dim = -2)
    (y_ref * grad_y).sum().backward()
    ref_dx = x_ref.grad.detach().clone()
    ref_pgrads = {k: p.grad.detach().clone() for k, p in jff.named_parameters()}
    jff.zero_grad()

    tok_types_list = [0] * 4 + [1] * 6 + [0] * 3
    shapes = torch.tensor([[[4, 1], [2, 3], [3, 1]]] * b)
    modes = [
        ('py_spans', lambda x: jff(x, modality_lens = span_lens, modality_types = span_types)),
        ('nd_tuple_lens', lambda x: jff(x, modality_lens = (4, (2, 3), 3), modality_types = span_types)),
        ('py_token_types', lambda x: jff(x, modality_types = tok_types_list)),
        ('tensor_lens', lambda x: jff(x, modality_lens = torch.tensor([list(span_lens)] * b), modality_types = span_types)),
        ('tensor_tok_types', lambda x: jff(x, modality_types = torch.tensor([tok_types_list] * b))),
        ('modality_shapes', lambda x: jff(x, modality_shapes = shapes, modality_types = span_types)),
    ]
    for name, fn in modes:
        x_i = x_base.clone().requires_grad_(True)
        y_i = fn(x_i)
        (y_i * grad_y).sum().backward()
        assert torch.allclose(y_i, y_ref, atol = 1e-5), f'{name} fwd mismatch'
        assert torch.allclose(x_i.grad, ref_dx, atol = 1e-5), f'{name} dx mismatch'
        for k, p in jff.named_parameters():
            assert torch.allclose(p.grad, ref_pgrads[k], atol = 1e-5), f'{name} param {k} mismatch'
        jff.zero_grad()


def test_joint_feedforward_hetero_dims_custom_modules_conditioning_and_padding():
    torch.manual_seed(302)
    b = 2

    # 1. Heterogeneous dims via tuple input + custom nn.Module
    ff_t = FeedForward(32, dim_out = 24, mult = 2, glu = True)
    ff_i = FeedForward(48, dim_out = 40, mult = 2, post_act_ln = True)
    custom = nn.Sequential(nn.Linear(16, 12), nn.SiLU())
    j_het = joint_feedforward(ff_t, ff_i, custom)
    assert j_het.dim is None and j_het.dim_out is None

    xt = torch.randn(b, 5, 32, requires_grad = True)
    xi = torch.randn(b, 16, 48, requires_grad = True)
    xc = torch.randn(b, 3, 16, requires_grad = True)
    yt, yi, yc = j_het((xt, xi, xc), modality_lens = (5, (4, 4), 3))
    assert torch.allclose(yt, ff_t(xt), atol = 1e-6)
    assert torch.allclose(yi, ff_i(xi), atol = 1e-6)
    assert torch.allclose(yc, custom(xc), atol = 1e-6)
    (yt.sum() + yi.sum() + yc.sum()).backward()
    assert xt.grad is not None and xi.grad is not None and xc.grad is not None

    # 2. deep_embed and cond_scale_offset (both glu=True and glu=False) across spans & ragged
    for glu in (False, True):
        f0 = FeedForward(32, mult = 2, glu = glu)
        f1 = FeedForward(32, mult = 2, glu = glu)
        jf = joint_feedforward(f0, f1)
        inner = 64 * (2 if glu else 1)

        x = torch.randn(b, 10, 32)
        de = torch.randn(b, 10, 32)
        cso = (torch.randn(b, 10, inner), torch.randn(b, 10, inner))

        y_ref = torch.cat((
            f0(x[:, :4], deep_embed = de[:, :4], cond_scale_offset = (cso[0][:, :4], cso[1][:, :4])),
            f1(x[:, 4:], deep_embed = de[:, 4:], cond_scale_offset = (cso[0][:, 4:], cso[1][:, 4:])),
        ), dim = -2)
        y_sp = jf(x, deep_embed = de, cond_scale_offset = cso, modality_lens = (4, 6))
        y_rg = jf(x, deep_embed = de, cond_scale_offset = cso, modality_lens = torch.tensor([[4, 6], [4, 6]]))
        assert torch.allclose(y_sp, y_ref, atol = 1e-5)
        assert torch.allclose(y_rg, y_ref, atol = 1e-5)

    # 3. Trailing padding, unassigned -1, empty batch item, all-empty, and bf16 autocast
    f0, f1 = FeedForward(32, mult = 2), FeedForward(32, mult = 2)
    jf = joint_feedforward(f0, f1)
    x = torch.randn(2, 10, 32, requires_grad = True)
    lens = torch.tensor([[0, 0], [3, 4]])
    y = jf(x, modality_lens = lens)
    assert (y[0] == 0).all() and (y[1, 7:] == 0).all()
    assert torch.allclose(y[1:, :3], f0(x[1:, :3].detach()), atol = 1e-5)
    assert torch.allclose(y[1:, 3:7], f1(x[1:, 3:7].detach()), atol = 1e-5)
    y.sum().backward()
    assert (x.grad[0] == 0).all() and (x.grad[1, 7:] == 0).all()

    assert (jf(torch.randn(2, 8, 32), modality_lens = (0, 0)) == 0).all()

    with torch.amp.autocast('cpu', dtype = torch.bfloat16):
        y_bf = jf(torch.randn(2, 10, 32), modality_lens = torch.tensor([[3, 5], [4, 4]]))
    assert y_bf.shape == (2, 10, 32) and not torch.isnan(y_bf).any()


@pytest.mark.skipif(FUSED_DEVICE is None, reason = 'No fused MPS or Triton CUDA backend available')
def test_joint_mot_block_shared_routing_attn_and_ff():
    """End-to-end MoT block composed cleanly from joint_attention + joint_feedforward sharing identical routing kwargs."""
    torch.manual_seed(303)
    device = FUSED_DEVICE
    dim = 32

    class JointMoTBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.attn_norm = joint_feedforward(RMSNorm(dim), RMSNorm(dim))
            self.attn = joint_attention(
                Attention(dim = dim, heads = 4, dim_head = 16, causal = True, flash = True),
                Attention(dim = dim, heads = 4, dim_head = 16, causal = False, flash = True),
                modality_pos_dims = (1, 2),
            )
            self.ff_norm = joint_feedforward(RMSNorm(dim), RMSNorm(dim))
            self.ff = joint_feedforward(
                FeedForward(dim, mult = 2, glu = True, swish = True),
                FeedForward(dim, mult = 2, glu = True, swish = True),
            )

        def forward(self, x, **routing_kw):
            x = x + self.attn(self.attn_norm(x, **routing_kw), **routing_kw)
            x = x + self.ff(self.ff_norm(x, **routing_kw), **routing_kw)
            return x

    block = JointMoTBlock(dim).to(device)
    opt = torch.optim.AdamW(block.parameters(), lr = 3e-3)

    x = torch.randn(2, 24, dim, device = device)
    target = torch.randn(2, 24, dim, device = device)
    shapes = torch.tensor([
        [[5, 1], [2, 6], [3, 1]],
        [[3, 1], [4, 4], [5, 1]],
    ], device = device)
    routing_kw = dict(modality_shapes = shapes, modality_types = (0, 1, 0))

    losses = []
    for _ in range(6):
        opt.zero_grad()
        y = block(x, **routing_kw)
        loss = (y - target).pow(2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]


# Phase 4: Two-lane fused PoPE (DualPolarPosEmb)

def _naive_dual_polar_joint_ref(
    joint: JointAttention,
    x: torch.Tensor,
    span_shapes: tuple[tuple[int, ...], ...],
    span_types: tuple[int, ...],
    mask: torch.Tensor | None = None,
    inter_pos_mode: str = 'collapsed',
):
    """Exact unfused PyTorch reference for JointAttention with two-lane intra/inter PoPE."""
    b, n, _ = x.shape
    device = x.device
    span_lens = tuple(math.prod(s) for s in span_shapes)
    chunks = x.split(span_lens, dim = -2)

    qs, ks, vs = [], [], []
    for chunk, m in zip(chunks, span_types):
        a = joint.attns[m]
        q = a.split_q_heads(a.to_q(chunk))
        k = a.split_k_heads(a.to_k(chunk))
        v = a.split_v_heads(a.to_v(chunk))
        if a.q_rmsnorm is not None:
            q = a.q_rmsnorm(q)
        if a.k_rmsnorm is not None:
            k = a.k_rmsnorm(k)
        if k.shape[1] != joint.heads:
            r = joint.heads // k.shape[1]
            k = repeat(k, 'b h n d -> b (r h) n d', r = r)
            v = repeat(v, 'b h n d -> b (r h) n d', r = r)
        qs.append(q)
        ks.append(k)
        vs.append(v)

    q = torch.cat(qs, dim = -2)
    k = torch.cat(ks, dim = -2)
    v = torch.cat(vs, dim = -2)

    mem_kv = joint._collect_mem_kv(b)
    num_prefix = 0
    if mem_kv is not None:
        mk, mv = mem_kv
        if mk.shape[1] != joint.heads:
            r = joint.heads // mk.shape[1]
            mk = repeat(mk, 'b h n d -> b (r h) n d', r = r)
            mv = repeat(mv, 'b h n d -> b (r h) n d', r = r)
        num_prefix = mk.shape[-2]
        k = torch.cat((mk, k), dim = -2)
        v = torch.cat((mv, v), dim = -2)

    # build intra/inter frequencies, per-token intra bias, span ids, and per-token causality
    intra_list, inter_pos_list, q_span_list, causal_list, q_ibias_list = [], [], [], [], []
    inter_cursor = 0
    for sid, (gshape, m) in enumerate(zip(span_shapes, span_types)):
        l = math.prod(gshape)
        d_m = joint.modality_pos_dims[m]
        if d_m == 0:
            fi = torch.zeros((1, l, joint.dim_head), device = device, dtype = torch.float32)
            bi = torch.zeros((joint.heads, l, joint.dim_head), device = device, dtype = torch.float32)
        elif d_m == 1:
            t = torch.arange(l, device = device, dtype = torch.float32)
            if joint.intra_rotary_centered and not joint.modality_causal[m] and l > 0:
                t = t - (l - 1) * 0.5
            fi, _ = joint.intra_polar_embs[m](t)
            fi = fi[:, 0] if fi.ndim == 4 else fi
            bi = repeat(joint.intra_polar_embs[m].clamped_bias.to(device).float(), 'h 1 d -> h l d', l = l)
        else:
            fi, _ = joint.intra_polar_embs[m].forward_from_grid_shape(gshape, centered = joint.intra_rotary_centered)
            fi = fi[:, 0] if fi.ndim == 4 else fi
            bi = repeat(joint.intra_polar_embs[m].clamped_bias.to(device).float(), 'h 1 d -> h l d', l = l)

        intra_list.append(fi.to(device = device, dtype = torch.float32))
        q_ibias_list.append(bi)
        q_span_list.append(torch.full((l,), sid, device = device, dtype = torch.long))
        causal_list.append(torch.full((l,), joint.modality_causal[m], device = device, dtype = torch.bool))

        advances = joint.modality_causal[m] if inter_pos_mode == 'collapsed' else (inter_pos_mode == 'token')
        if advances:
            inter_pos_list.append(torch.arange(l, device = device, dtype = torch.float32) + float(inter_cursor))
            inter_cursor += l
        else:
            inter_pos_list.append(torch.full((l,), float(inter_cursor), device = device, dtype = torch.float32))
            inter_cursor += 1

    f_intra = torch.cat(intra_list, dim = -2)                                          # (1, n, d)
    f_inter, _ = joint.inter_polar_emb(torch.cat(inter_pos_list, dim = -1))
    f_inter = (f_inter[:, 0] if f_inter.ndim == 4 else f_inter).to(device = device, dtype = torch.float32)
    q_ibias = rearrange(torch.cat(q_ibias_list, dim = 1), 'h n d -> 1 h n d')          # (1, h, n, d)
    q_ebias = rearrange(joint.inter_polar_emb.clamped_bias.to(device).float(), 'h 1 d -> 1 h 1 d')

    q_span = torch.cat(q_span_list, dim = 0)
    is_causal_tok = torch.cat(causal_list, dim = 0)

    if num_prefix > 0:
        f_k_intra = torch.nn.functional.pad(f_intra, (0, 0, num_prefix, 0), value = 0.)
        f_k_inter = torch.nn.functional.pad(f_inter, (0, 0, num_prefix, 0), value = 0.)
        k_span = torch.nn.functional.pad(q_span, (num_prefix, 0), value = -1)
    else:
        f_k_intra, f_k_inter, k_span = f_intra, f_inter, q_span

    mu_q = torch.nn.functional.softplus(q.float())
    mu_k = torch.nn.functional.softplus(k.float())

    q_ai = rearrange(f_intra, '1 n d -> 1 1 n d') - q_ibias
    q_ae = rearrange(f_inter, '1 n d -> 1 1 n d') - q_ebias
    k_ai = rearrange(f_k_intra, '1 n d -> 1 1 n d')
    k_ae = rearrange(f_k_inter, '1 n d -> 1 1 n d')

    scale = joint.attns[0].attend.scale or (joint.dim_head ** -0.5)
    sim_intra = (
        einsum(mu_q * q_ai.cos(), mu_k * k_ai.cos(), 'b h i d, b h j d -> b h i j')
        + einsum(mu_q * q_ai.sin(), mu_k * k_ai.sin(), 'b h i d, b h j d -> b h i j')
    ) * scale
    sim_inter = (
        einsum(mu_q * q_ae.cos(), mu_k * k_ae.cos(), 'b h i d, b h j d -> b h i j')
        + einsum(mu_q * q_ae.sin(), mu_k * k_ae.sin(), 'b h i d, b h j d -> b h i j')
    ) * scale

    same_span = einx.equal('i, j -> 1 1 i j', q_span, k_span) & rearrange(q_span >= 0, 'i -> 1 1 i 1')
    sim = torch.where(same_span, sim_intra, sim_inter)

    if joint.all_causal:
        causal_allow = torch.ones((n, n), device = device, dtype = torch.bool).tril()
        if num_prefix > 0:
            causal_allow = torch.nn.functional.pad(causal_allow, (num_prefix, 0), value = True)
        sim = sim.masked_fill(rearrange(~causal_allow, 'i j -> 1 1 i j'), float('-inf'))
    elif joint.mixed_causal:
        causal_allow = torch.ones((n, n), device = device, dtype = torch.bool).tril()
        same_q = einx.equal('i, j -> i j', q_span, q_span) & rearrange(q_span >= 0, 'i -> i 1')
        allow = causal_allow | (same_q & rearrange(~is_causal_tok, 'i -> i 1'))
        if num_prefix > 0:
            allow = torch.nn.functional.pad(allow, (num_prefix, 0), value = True)
        sim = sim.masked_fill(rearrange(~allow, 'i j -> 1 1 i j'), float('-inf'))

    if mask is not None:
        km = torch.nn.functional.pad(mask, (num_prefix, 0), value = True) if num_prefix > 0 else mask
        sim = sim.masked_fill(rearrange(~km, 'b j -> b 1 1 j'), float('-inf'))

    attn = sim.softmax(dim = -1).to(v.dtype)
    out = einsum(attn, v, 'b h i j, b h j d -> b h i d')

    out_chunks = out.split(span_lens, dim = -2)
    y_parts = []
    for oc, m in zip(out_chunks, span_types):
        a = joint.attns[m]
        y_parts.append(a.to_out(a.merge_heads(oc)))
    y = torch.cat(y_parts, dim = -2)
    if mask is not None:
        y = einx.multiply('b n d, b n -> b n d', y, mask)
    return y


def test_multi_axis_polar_embedding():
    torch.manual_seed(401)

    # 1D backward compatibility
    p1 = PolarEmbedding(32, heads = 4)
    f1, b1 = p1.forward_from_seq_len(10)
    assert f1.shape == (1, 1, 10, 32) and b1.shape == (4, 1, 32)

    # 2D & 3D shift invariance (with non-zero learned bias and both interleaved modes)
    for num_axes, axis_dims, interleaved in [
        (2, None, True),
        (2, None, False),
        (2, (12, 20), True),
        (3, None, True),
        (3, (10, 11, 11), False),
    ]:
        pe = PolarEmbedding(32, heads = 4, bias_uniform_init = True, num_axes = num_axes, axis_dims = axis_dims, interleaved = interleaved)
        q = torch.randn(1, 4, 12, 32)
        k = torch.randn(1, 4, 12, 32)
        coords = torch.randint(-5, 10, (1, 12, num_axes)).float()
        shift = torch.tensor([[3.5] * num_axes])

        f_base, bias = pe(coords)
        f_shift, _ = pe(coords + shift)
        assert f_base.shape == (1, 1, 12, 32) and bias.shape == (4, 1, 32)

        sim_base = torch.einsum(
            'b h i d, b h j d -> b h i j',
            apply_polar_pos_emb(q, f_base, bias),
            apply_polar_pos_emb(k, f_base),
        )
        sim_shift = torch.einsum(
            'b h i d, b h j d -> b h i j',
            apply_polar_pos_emb(q, f_shift, bias),
            apply_polar_pos_emb(k, f_shift),
        )
        assert torch.allclose(sim_base, sim_shift, atol = 1e-4)

        # verify gradient flows cleanly into learned bias
        sim_base.sum().backward()
        assert pe.learned_bias.grad is not None and pe.learned_bias.grad.abs().max() > 0

    # forward_from_grid_shape centered vs uncentered have identical relative dot products
    pe2d = PolarEmbedding(32, heads = 2, bias_uniform_init = True, num_axes = 2)
    f_raw, b_raw = pe2d.forward_from_grid_shape((4, 5), centered = False)
    f_cen, b_cen = pe2d.forward_from_grid_shape((4, 5), centered = True)
    assert f_raw.shape == (1, 1, 20, 32)
    q = torch.randn(1, 2, 20, 32)
    k = torch.randn(1, 2, 20, 32)
    s_raw = torch.einsum('b h i d, b h j d -> b h i j', apply_polar_pos_emb(q, f_raw, b_raw), apply_polar_pos_emb(k, f_raw))
    s_cen = torch.einsum('b h i d, b h j d -> b h i j', apply_polar_pos_emb(q, f_cen, b_cen), apply_polar_pos_emb(k, f_cen))
    assert torch.allclose(s_raw, s_cen, atol = 1e-4)


def test_dual_polar_enforces_fused_only():
    # 1. Init-time enforcement: flash = False rejected when pos_emb_type = 'polar'
    with pytest.raises(AssertionError, match = 'flash = True'):
        joint_attention(
            Attention(dim = 32, heads = 4, dim_head = 16, flash = False),
            Attention(dim = 32, heads = 4, dim_head = 16, flash = False),
            modality_pos_dims = (1, 2),
            pos_emb_type = 'polar',
        )

    # 2. add_zero_kv rejected with dual polar
    with pytest.raises(AssertionError, match = 'add_zero_kv'):
        joint_attention(
            Attention(dim = 32, heads = 4, dim_head = 16, flash = True, add_zero_kv = True),
            Attention(dim = 32, heads = 4, dim_head = 16, flash = True, add_zero_kv = True),
            modality_pos_dims = (1, 2),
            pos_emb_type = 'polar',
        )

    # 3. Talking heads rejected with dual polar
    with pytest.raises(AssertionError, match = 'talking heads'):
        joint_attention(
            Attention(dim = 32, heads = 4, dim_head = 16, flash = True, pre_talking_heads = True),
            Attention(dim = 32, heads = 4, dim_head = 16, flash = True, pre_talking_heads = True),
            modality_pos_dims = (1, 2),
            pos_emb_type = 'polar',
        )

    # 4. Mixing rotary and polar init args rejected
    with pytest.raises(AssertionError, match = 'mix|conflicts'):
        joint_attention(
            Attention(dim = 32, heads = 4, dim_head = 16, flash = True),
            Attention(dim = 32, heads = 4, dim_head = 16, flash = True),
            pos_emb_type = 'polar',
            inter_rotary_emb = RotaryEmbedding(16),
        )

    # 5. Runtime enforcement on CPU (no fused backend): refuses unfused fallback
    joint_cpu = joint_attention(
        Attention(dim = 32, heads = 4, dim_head = 16, causal = True, flash = True),
        Attention(dim = 32, heads = 4, dim_head = 16, causal = False, flash = True),
        modality_pos_dims = (1, 2),
        pos_emb_type = 'polar',
    )
    with pytest.raises(RuntimeError, match = 'fused'):
        joint_cpu(torch.randn(1, 20, 32), modality_lens = (4, (4, 4)))

    # 6. Passing rotary lanes to a polar JointAttention rejected
    r = RotaryEmbedding(16)
    fr = r.forward_from_seq_len(20)
    with pytest.raises(AssertionError, match = 'polar'):
        joint_cpu(torch.randn(1, 20, 32), modality_lens = (4, (4, 4)), intra_rotary_pos_emb = fr, inter_rotary_pos_emb = fr)

    # 7. Explicit intra/inter polar on flash = False refuses unfused fallback
    joint_unfused = joint_attention(
        Attention(dim = 32, heads = 4, dim_head = 16, flash = False),
        Attention(dim = 32, heads = 4, dim_head = 16, flash = False),
    )
    pe = PolarEmbedding(16, heads = 4)
    fp = pe.forward_from_seq_len(12)
    with pytest.raises(RuntimeError, match = 'fused'):
        joint_unfused(torch.randn(1, 12, 32), modality_lens = (4, 8), intra_polar_pos_emb = fp, inter_polar_pos_emb = fp)

    # 8. Standalone Attend / Attention with dual_polar_pos_emb refuses unfused / add_zero_kv
    span = torch.zeros(1, 8, dtype = torch.int32)
    fp8 = pe.forward_from_seq_len(8)
    dual = DualPolarPosEmb(fp8, fp8[0], fp8, fp8[0], span, span)
    with pytest.raises(RuntimeError, match = 'flash = True'):
        Attend(flash = False)(torch.randn(1, 4, 8, 16), torch.randn(1, 4, 8, 16), torch.randn(1, 4, 8, 16), dual_polar_pos_emb = dual)
    with pytest.raises(RuntimeError, match = 'add_zero_kv'):
        Attend(flash = True, add_zero_kv = True)(torch.randn(1, 4, 8, 16), torch.randn(1, 4, 8, 16), torch.randn(1, 4, 8, 16), dual_polar_pos_emb = dual)
    with pytest.raises(RuntimeError, match = 'fused'):
        Attention(dim = 32, heads = 4, dim_head = 16, flash = False)(torch.randn(1, 8, 32), dual_polar_pos_emb = dual)

    # 9. On MPS, passing attn_bias (unsupported by fused MPS flash) refuses unfused fallback
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        joint_mps = joint_cpu.to('mps')
        with pytest.raises(RuntimeError, match = 'fused'):
            joint_mps(
                torch.randn(1, 20, 32, device = 'mps'),
                modality_lens = (4, (4, 4)),
                attn_bias = torch.zeros(1, 4, 20, 20, device = 'mps'),
            )


@pytest.mark.skipif(FUSED_DEVICE is None, reason = 'No fused MPS or Triton CUDA backend available')
@pytest.mark.parametrize('dim_head,inter_pos_mode', [(64, 'collapsed'), (32, 'span'), (64, 'token')])
def test_fused_dual_polar_exact_fwd_bwd_reference(dim_head, inter_pos_mode):
    torch.manual_seed(402)
    device = FUSED_DEVICE
    dim = 64

    # 4 modalities: 1D causal text, 2D non-causal image, 3D non-causal video, 0D NoPE registers
    # with heterogeneous kv_heads, num_mem_kv prefix tokens, and non-zero uniform PoPE biases
    a_text = Attention(dim = dim, heads = 4, kv_heads = 2, dim_head = dim_head, causal = True, flash = True, num_mem_kv = 1).to(device)
    a_img  = Attention(dim = dim, heads = 4, kv_heads = 4, dim_head = dim_head, causal = False, flash = True, num_mem_kv = 1).to(device)
    a_vid  = Attention(dim = dim, heads = 4, kv_heads = 2, dim_head = dim_head, causal = False, flash = True).to(device)
    a_reg  = Attention(dim = dim, heads = 4, kv_heads = 1, dim_head = dim_head, causal = False, flash = True).to(device)

    joint = joint_attention(
        a_text, a_img, a_vid, a_reg,
        modality_pos_dims = (1, 2, 3, 0),
        pos_emb_type = 'polar',
        inter_pos_mode = inter_pos_mode,
        polar_bias_uniform_init = True,
    )
    assert joint.has_dual_polar and not joint.has_dual_rotary
    assert joint.intra_polar_embs[3] is None  # 0D modality has zero unused bias params

    # Spans straddling tile boundaries: 11 + 36 + 9 + 24 + 5 = 85 tokens
    span_shapes = ((11,), (6, 6), (9,), (2, 3, 4), (5,))
    span_types = (0, 1, 0, 2, 3)
    modality_lens = (11, (6, 6), 9, (2, 3, 4), 5)
    seq_len = sum(math.prod(s) for s in span_shapes)

    x_base = torch.randn(2, seq_len, dim, device = device)
    mask = torch.ones(2, seq_len, dtype = torch.bool, device = device)
    mask[0, -2:] = False
    grad_y = torch.randn(2, seq_len, dim, device = device)

    # Fused forward + backward
    x_fused = x_base.clone().requires_grad_(True)
    y_fused = joint(x_fused, mask = mask, modality_lens = modality_lens, modality_types = span_types)
    (y_fused * grad_y).sum().backward()
    fused_param_grads = {name: p.grad.detach().clone() for name, p in joint.named_parameters() if p.grad is not None}
    fused_x_grad = x_fused.grad.detach().clone()
    joint.zero_grad()

    # Exact naive reference forward + backward
    x_ref = x_base.clone().requires_grad_(True)
    y_ref = _naive_dual_polar_joint_ref(joint, x_ref, span_shapes, span_types, mask = mask, inter_pos_mode = inter_pos_mode)
    (y_ref * grad_y).sum().backward()

    assert torch.allclose(y_fused, y_ref, atol = 3e-4), f'max fwd err={(y_fused - y_ref).abs().max().item()}'
    assert torch.allclose(fused_x_grad, x_ref.grad, atol = 5e-4), f'max dx err={(fused_x_grad - x_ref.grad).abs().max().item()}'

    # Confirm all 3 active intra biases + inter bias received exact non-zero grads
    for bname in ('intra_polar_embs.0.learned_bias', 'intra_polar_embs.1.learned_bias', 'intra_polar_embs.2.learned_bias', 'inter_polar_emb.learned_bias'):
        assert bname in fused_param_grads and fused_param_grads[bname].abs().max() > 0, f'missing/zero grad on {bname}'

    for name, p in joint.named_parameters():
        if p.grad is not None:
            assert torch.allclose(fused_param_grads[name], p.grad, atol = 8e-4), (
                f'param {name} grad mismatch: {(fused_param_grads[name] - p.grad).abs().max().item()}'
            )


@pytest.mark.skipif(FUSED_DEVICE is None, reason = 'No fused MPS or Triton CUDA backend available')
def test_fused_dual_polar_zero_corner_bias_and_zero_spatial_bleed():
    """Falsification test: collapsed inter-lane PoPE has zero corner bias and zero cross-image 2D bleed."""
    torch.manual_seed(403)
    device = FUSED_DEVICE
    dim = 32

    a_text = Attention(dim = dim, heads = 4, dim_head = 16, causal = True, flash = True).to(device)
    a_img = Attention(dim = dim, heads = 4, dim_head = 16, causal = False, flash = True).to(device)
    joint = joint_attention(
        a_text, a_img,
        modality_pos_dims = (1, 2),
        pos_emb_type = 'polar',
        inter_pos_mode = 'collapsed',
        polar_bias_uniform_init = True,
    )

    # 1. Zero corner bias: uniform 4x4 image after text -> every pixel attends to text identically
    x_text = torch.randn(1, 5, dim, device = device)
    pixel = torch.randn(1, 1, dim, device = device)
    x_img_uniform = repeat(pixel, '1 1 d -> 1 n d', n = 16).clone()
    x_img_permuted = x_img_uniform.clone()
    y_u = joint(torch.cat((x_text, x_img_uniform), dim = -2), modality_lens = (5, (4, 4)), modality_types = (0, 1))
    # Compare text output when a single different pixel is placed at corner (0,0) vs opposite corner (3,3)
    marker = torch.randn(1, 1, dim, device = device)
    img_tl = x_img_uniform.clone()
    img_tl[:, 0] = marker
    img_br = x_img_uniform.clone()
    img_br[:, 15] = marker
    x_ans = torch.randn(1, 3, dim, device = device)
    y_tl = joint(torch.cat((x_text, img_tl, x_ans), dim = -2), modality_lens = (5, (4, 4), 3), modality_types = (0, 1, 0))
    y_br = joint(torch.cat((x_text, img_br, x_ans), dim = -2), modality_lens = (5, (4, 4), 3), modality_types = (0, 1, 0))
    # Answer text attends to image purely through the collapsed inter lane -> identical whether marker is at (0,0) or (3,3)!
    assert torch.allclose(y_tl[:, -3:], y_br[:, -3:], atol = 1e-4)

    # 2. Zero spatial bleed across two independent images: flipping image 1's spatial layout changes
    #    image 2's output by ZERO because image 2 attends to image 1 via the collapsed inter lane!
    img1 = torch.randn(1, 9, dim, device = device)
    img1_flipped = img1.flip(dims = (1,))
    img2 = torch.randn(1, 9, dim, device = device)
    y_a = joint(torch.cat((img1, x_text, img2), dim = -2), modality_lens = ((3, 3), 5, (3, 3)), modality_types = (1, 0, 1))
    y_b = joint(torch.cat((img1_flipped, x_text, img2), dim = -2), modality_lens = ((3, 3), 5, (3, 3)), modality_types = (1, 0, 1))
    assert torch.allclose(y_a[:, -9:], y_b[:, -9:], atol = 1e-4)
    # Meanwhile, within image 1 itself, flipping DOES change image 1's output (2D intra lane active!)
    assert (y_a[:, :9].flip(dims = (1,)) - y_b[:, :9]).abs().max() > 1e-3


@pytest.mark.skipif(FUSED_DEVICE is None, reason = 'No fused MPS or Triton CUDA backend available')
def test_fused_dual_polar_kv_cache_ragged_dtypes_and_double_backward():
    torch.manual_seed(404)
    device = FUSED_DEVICE
    dim = 32

    # 1. Streaming multimodal KV cache: [text(5), img1(3x3), text(1), img2(2x3), text(1)]
    a_text = Attention(dim = dim, heads = 4, kv_heads = 2, dim_head = 32, causal = True, flash = True).to(device)
    a_img = Attention(dim = dim, heads = 4, kv_heads = 2, dim_head = 32, causal = False, flash = True).to(device)
    joint = joint_attention(
        a_text, a_img,
        modality_pos_dims = (1, 2),
        pos_emb_type = 'polar',
        inter_pos_mode = 'collapsed',
        polar_bias_uniform_init = True,
    )

    x_t0 = torch.randn(2, 5, dim, device = device)
    x_i1 = torch.randn(2, 9, dim, device = device)
    x_t1 = torch.randn(2, 1, dim, device = device)
    x_i2 = torch.randn(2, 6, dim, device = device)
    x_t2 = torch.randn(2, 1, dim, device = device)

    x_full = torch.cat((x_t0, x_i1, x_t1, x_i2, x_t2), dim = -2)
    y_full = joint(x_full, modality_lens = (5, (3, 3), 1, (2, 3), 1), modality_types = (0, 1, 0, 1, 0))

    y0, c = joint(torch.cat((x_t0, x_i1), dim = -2), modality_lens = (5, (3, 3)), modality_types = (0, 1), return_intermediates = True)
    y1, c = joint(x_t1, modality_types = 0, cache = c, return_intermediates = True)
    y2, c = joint(x_i2, modality_lens = ((2, 3),), modality_types = (1,), cache = c, return_intermediates = True)
    y3, c = joint(x_t2, modality_types = 0, cache = c, return_intermediates = True)
    y_stream = torch.cat((y0, y1, y2, y3), dim = -2)
    assert torch.allclose(y_stream, y_full, atol = 2e-4), f'kv cache err={(y_stream - y_full).abs().max().item()}'

    # 2. Ragged modality_shapes parity vs uniform spans (fwd + bwd including bias grads) with intra_rotary_centered=True
    joint_c = joint_attention(
        Attention(dim = dim, heads = 4, dim_head = 32, causal = True, flash = True).to(device),
        Attention(dim = dim, heads = 4, dim_head = 32, causal = False, flash = True).to(device),
        modality_pos_dims = (1, 2),
        pos_emb_type = 'polar',
        intra_rotary_centered = True,
        polar_bias_uniform_init = True,
    )
    x_rag = torch.randn(2, 20, dim, device = device)
    shapes = torch.tensor([[[5, 1], [3, 4], [3, 1]], [[5, 1], [3, 4], [3, 1]]], device = device)
    x_a = x_rag.clone().requires_grad_(True)
    y_sp = joint_c(x_a, modality_lens = (5, (3, 4), 3), modality_types = (0, 1, 0))
    y_sp.pow(2).mean().backward()
    g_sp = x_a.grad.detach().clone()
    b0_sp = joint_c.intra_polar_embs[0].learned_bias.grad.detach().clone()
    b1_sp = joint_c.intra_polar_embs[1].learned_bias.grad.detach().clone()
    joint_c.zero_grad()

    x_b = x_rag.clone().requires_grad_(True)
    y_rg = joint_c(x_b, modality_shapes = shapes, modality_types = (0, 1, 0))
    y_rg.pow(2).mean().backward()
    assert torch.allclose(y_sp, y_rg, atol = 1e-5)
    assert torch.allclose(g_sp, x_b.grad, atol = 1e-5)
    assert torch.allclose(b0_sp, joint_c.intra_polar_embs[0].learned_bias.grad, atol = 1e-5)
    assert torch.allclose(b1_sp, joint_c.intra_polar_embs[1].learned_bias.grad, atol = 1e-5)
    joint_c.zero_grad()

    # 3. Auto-inference of pos_emb_type='polar' from custom intra_polar_embs + fp16/bf16 fwd+bwd
    p0 = PolarEmbedding(32, heads = 4, num_axes = 1, bias_uniform_init = True).to(device)
    p1 = PolarEmbedding(32, heads = 4, num_axes = 2, bias_uniform_init = True).to(device)
    joint_custom = joint_attention(
        Attention(dim = dim, heads = 4, dim_head = 32, causal = True, flash = True).to(device),
        Attention(dim = dim, heads = 4, dim_head = 32, causal = False, flash = True).to(device),
        intra_polar_embs = (p0, p1),
    )
    assert joint_custom.has_dual_polar and joint_custom.modality_pos_dims == (1, 2)

    for dtype in (torch.float16, torch.bfloat16):
        jc = joint_custom.to(dtype = dtype)
        xd = torch.randn(2, 20, dim, device = device, dtype = dtype, requires_grad = True)
        yd = jc(xd, modality_lens = (4, (4, 4)), modality_types = (0, 1))
        assert yd.dtype == dtype and not torch.isnan(yd).any()
        yd.float().pow(2).mean().backward()
        assert xd.grad is not None and not torch.isnan(xd.grad).any()
        jc.zero_grad()
    joint_custom.float()

    # 4. Double backward (create_graph=True) wrt x and PoPE learned biases
    x_dd = torch.randn(1, 14, dim, device = device, requires_grad = True)
    y_dd = joint_c(x_dd, modality_lens = (5, (3, 3)), modality_types = (0, 1))
    g1_x, g1_b1, g1_be = torch.autograd.grad(
        y_dd.pow(2).sum(),
        (x_dd, joint_c.intra_polar_embs[1].learned_bias, joint_c.inter_polar_emb.learned_bias),
        create_graph = True,
    )
    loss2 = g1_x.pow(2).sum() + g1_b1.pow(2).sum() + g1_be.pow(2).sum()
    g2_x, g2_b1, g2_be = torch.autograd.grad(
        loss2, (x_dd, joint_c.intra_polar_embs[1].learned_bias, joint_c.inter_polar_emb.learned_bias)
    )
    for g in (g2_x, g2_b1, g2_be):
        assert torch.isfinite(g).all() and g.abs().max() > 0


@pytest.mark.skipif(not is_triton_flash_available(), reason = 'Triton CUDA flash attention not available')
@pytest.mark.parametrize('dim_qk,bias_mode,l2_dist,causal', [
    (64, 'single', False, False),
    (64, 'multi', False, True),
    (48, 'none', False, False),
    (128, 'multi', True, False),
])
def test_triton_cuda_dual_polar_direct_kernel_and_extras(dim_qk, bias_mode, l2_dist, causal):
    torch.manual_seed(405)
    device = torch.device('cuda')
    b, h, kvh, nq, nk = 2, 4, 2, 36, 40
    prefix_kv = 4
    dv_dim = 64

    q = torch.randn(b, h, nq, dim_qk, device = device, requires_grad = True)
    k = torch.randn(b, kvh, nk, dim_qk, device = device, requires_grad = True)
    v = torch.randn(b, kvh, nk, dv_dim, device = device, requires_grad = True)

    q_if = torch.randn(b, nq, dim_qk, device = device)
    k_if = torch.randn(b, nk - prefix_kv, dim_qk, device = device)
    q_ef = torch.randn(b, nq, dim_qk, device = device)
    k_ef = torch.randn(b, nk - prefix_kv, dim_qk, device = device)

    q_span = torch.tensor([[0] * 12 + [1] * 12 + [2] * 12] * b, dtype = torch.int32, device = device)
    k_span = torch.tensor([[0] * 12 + [1] * 12 + [2] * 12] * b, dtype = torch.int32, device = device)

    if bias_mode == 'none':
        bi = be = q_bid = None
    elif bias_mode == 'single':
        bi = torch.randn(h, dim_qk, device = device, requires_grad = True)
        be = torch.randn(h, dim_qk, device = device, requires_grad = True)
        q_bid = None
    else:
        bi = torch.randn(2, h, dim_qk, device = device, requires_grad = True)
        be = torch.randn(h, dim_qk, device = device, requires_grad = True)
        q_bid = torch.tensor([[0] * 12 + [1] * 12 + [-1] * 12] * b, dtype = torch.int32, device = device)

    attn_bias = torch.randn(b, h, nq, nk, device = device, requires_grad = True) * 0.2
    sink = torch.randn(b, h, nq, device = device, requires_grad = True) * 0.3
    softclamp = 30.0 if not l2_dist else 0.0
    scale = dim_qk ** -0.5

    dual = DualPolarPosEmb(
        q_intra = (q_if, bi), k_intra = k_if,
        q_inter = (q_ef, be), k_inter = k_ef,
        q_span_ids = q_span, k_span_ids = k_span,
        q_intra_bias_ids = q_bid,
    )

    out_f = triton_flash_attention(
        q, k, v,
        causal = causal,
        scale = scale,
        attn_bias = attn_bias,
        l2_distance = l2_dist,
        softclamp_value = softclamp,
        sink_logits = sink,
        gqa_mod_layout = True,
        dual_polar_pos_emb = dual,
        pos_emb_prefix_kv = prefix_kv,
    )
    go = torch.randn_like(out_f)
    inputs_f = [t for t in (q, k, v, attn_bias, sink, bi, be) if t is not None]
    need_d2 = (dim_qk == 64 and bias_mode == 'multi')
    grads_f = torch.autograd.grad((out_f * go).sum(), inputs_f, retain_graph = need_d2)

    # Exact PyTorch reference (GQA follows x_transformers repeat convention: kv_head = head % kvh)
    mu_q = torch.nn.functional.softplus(q.float())
    mu_k = torch.nn.functional.softplus(repeat(k.float(), 'b kvh n d -> b (r kvh) n d', r = h // kvh))
    vr = repeat(v.float(), 'b kvh n d -> b (r kvh) n d', r = h // kvh)

    ki_p = torch.nn.functional.pad(k_if, (0, 0, prefix_kv, 0), value = 0.)
    ke_p = torch.nn.functional.pad(k_ef, (0, 0, prefix_kv, 0), value = 0.)
    ks_p = torch.nn.functional.pad(k_span, (prefix_kv, 0), value = -1)

    if bias_mode == 'none':
        bi_tok = torch.zeros(b, h, nq, dim_qk, device = device)
        be_tok = torch.zeros(b, h, 1, dim_qk, device = device)
    elif bias_mode == 'single':
        bi_tok = repeat(bi.float(), 'h d -> b h n d', b = b, n = nq)
        be_tok = rearrange(be.float(), 'h d -> 1 h 1 d')
    else:
        bi_safe = rearrange(bi.float()[q_bid.clamp(min = 0).long()], 'b n h d -> b h n d')
        bi_tok = bi_safe.masked_fill(rearrange(q_bid < 0, 'b n -> b 1 n 1'), 0.)
        be_tok = rearrange(be.float(), 'h d -> 1 h 1 d')

    qai = rearrange(q_if, 'b n d -> b 1 n d') - bi_tok
    qae = rearrange(q_ef, 'b n d -> b 1 n d') - be_tok
    kai = rearrange(ki_p, 'b n d -> b 1 n d')
    kae = rearrange(ke_p, 'b n d -> b 1 n d')

    dot_i = (
        einsum(mu_q * qai.cos(), mu_k * kai.cos(), 'b h i d, b h j d -> b h i j')
        + einsum(mu_q * qai.sin(), mu_k * kai.sin(), 'b h i d, b h j d -> b h i j')
    )
    dot_e = (
        einsum(mu_q * qae.cos(), mu_k * kae.cos(), 'b h i d, b h j d -> b h i j')
        + einsum(mu_q * qae.sin(), mu_k * kae.sin(), 'b h i d, b h j d -> b h i j')
    )
    same = einx.equal('b i, b j -> b 1 i j', q_span, ks_p) & rearrange(q_span >= 0, 'b i -> b 1 i 1')
    dot = torch.where(same, dot_i, dot_e)
    if l2_dist:
        sim = (2. * dot - reduce(mu_q.pow(2), 'b h i d -> b h i 1', 'sum') - reduce(mu_k.pow(2), 'b h j d -> b h 1 j', 'sum')) * scale
    else:
        sim = dot * scale
    sim = sim + attn_bias.float()
    if softclamp > 0:
        sim = torch.tanh(sim / softclamp) * softclamp
    if causal:
        dist = einx.subtract('i, j -> 1 1 i j', torch.arange(nq, device = device) + (nk - nq), torch.arange(nk, device = device))
        sim = sim.masked_fill(dist < 0, float('-inf'))

    lse_full = torch.logaddexp(sim.logsumexp(dim = -1, keepdim = True), rearrange(sink.float(), 'b h n -> b h n 1'))
    probs = (sim - lse_full).exp()
    out_r = einsum(probs, vr, 'b h i j, b h j d -> b h i d')
    grads_r = torch.autograd.grad((out_r * go.float()).sum(), inputs_f, retain_graph = need_d2)

    assert torch.allclose(out_f.float(), out_r, atol = 3e-4), f'fwd err={(out_f.float() - out_r).abs().max().item()}'
    for idx, (gf, gr) in enumerate(zip(grads_f, grads_r)):
        assert torch.allclose(gf.float(), gr, atol = 6e-4), f'grad[{idx}] err={(gf.float() - gr).abs().max().item()}'

    # Also verify double backward through triton_flash_attention with dual_polar_pos_emb on one config
    if need_d2:
        g1 = torch.autograd.grad((out_f * go).sum(), (q, k, v, bi, be), create_graph = True)
        g2 = torch.autograd.grad(sum(t.pow(2).sum() for t in g1), (q, k, v, bi, be))
        g1_r = torch.autograd.grad((out_r * go.float()).sum(), (q, k, v, bi, be), create_graph = True)
        g2_r = torch.autograd.grad(sum(t.pow(2).sum() for t in g1_r), (q, k, v, bi, be))
        for idx, (a, c) in enumerate(zip(g2, g2_r)):
            assert torch.allclose(a.float(), c, atol = 5e-4), f'd2 grad[{idx}] err={(a.float() - c).abs().max().item()}'





