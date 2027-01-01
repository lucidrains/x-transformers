from __future__ import annotations

import pytest
import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange, repeat

from x_transformers import (
    Attend,
    Attention,
    Decoder,
    Encoder,
    LearnedDistanceAttend,
    LearnedDistanceMLP,
    TransformerWrapper,
    learned_distance_pairwise,
    use_distance_backend,
)
from x_transformers.attend.learned_distance_mlp import ACTIVATION_NAME_TO_ID, extract_fusable_mlp
from x_transformers.attend.mps_learned_distance import (
    is_mps_learned_distance_available,
    mps_learned_distance_flash_attention,
    mps_learned_distance_pairwise,
)
from x_transformers.attend.triton_learned_distance import (
    is_triton_learned_distance_available,
    triton_learned_distance_flash_attention,
    triton_learned_distance_pairwise,
)

param = pytest.mark.parametrize

HAS_MPS = is_mps_learned_distance_available()
HAS_TRITON = is_triton_learned_distance_available()

ALL_ACTIVATIONS = (
    'silu', 'gelu', 'gelu_tanh', 'relu', 'relu_squared',
    'tanh', 'sigmoid', 'softplus', 'leaky_relu', 'mish', 'abs', 'square'
)

DTYPE_TOLS = {
    torch.float32: (3e-4, 2e-3),
    torch.float16: (5e-3, 3e-2),
    torch.bfloat16: (3e-2, 5e-2),
}

def clone_for_grad(*tensors, dtype = None):
    out = []
    for t in tensors:
        c = t.detach().clone()
        if dtype is not None:
            c = c.to(dtype)
        out.append(c.requires_grad_(True))
    return tuple(out)

def naive_mlp_pairwise_ref(q, k, mlp, gqa_mod_layout = True):
    """ Exact ground-truth unfactorized reference: literally computes MLP(q_i - k_j) """
    if k.ndim == 3:
        k = rearrange(k, 'b n d -> b 1 n d')
    h, kvh = q.shape[1], k.shape[1]
    if kvh < h:
        g = h // kvh
        pattern = 'b hkv j d -> b (g hkv) j d' if gqa_mod_layout else 'b hkv j d -> b (hkv g) j d'
        k = repeat(k, pattern, g = g)
    diff = rearrange(q, 'b h i d -> b h i 1 d') - rearrange(k, 'b h j d -> b h 1 j d')
    return mlp.forward_diff(diff)

def eager_attention_ref(
    q, k, v, mlp,
    *,
    causal = False,
    scale = 1.0,
    key_mask = None,
    attn_mask = None,
    attn_bias = None,
    softclamp_value = None,
    sink_logits = None,
    window_size = None,
    gqa_mod_layout = True
):
    b, h, nq, _ = q.shape
    if k.ndim == 3:
        k = rearrange(k, 'b n d -> b 1 n d')
        v = rearrange(v, 'b n d -> b 1 n d')
    kvh, nk = k.shape[1], k.shape[2]

    sim = naive_mlp_pairwise_ref(q, k, mlp, gqa_mod_layout = gqa_mod_layout) * scale
    if attn_bias is not None:
        sim = sim + attn_bias
    if softclamp_value is not None and softclamp_value > 0.:
        sim = torch.tanh(sim / softclamp_value) * softclamp_value

    valid = torch.ones((b, h, nq, nk), device = q.device, dtype = torch.bool)
    offset = nk - nq
    q_pos = torch.arange(nq, device = q.device)[:, None]
    k_pos = torch.arange(nk, device = q.device)[None, :]
    if causal:
        valid = valid & (k_pos <= q_pos + offset)
    if window_size is not None and window_size > 0:
        valid = valid & (k_pos >= q_pos + offset - window_size + 1)
    if key_mask is not None:
        km = key_mask[:, None, None, :] if key_mask.ndim == 2 else key_mask
        valid = valid & km
    if attn_mask is not None:
        am = attn_mask
        if am.ndim == 2:
            am = am[None, None, :, :]
        elif am.ndim == 3:
            am = am[:, None, :, :] if am.shape[0] == b else am[None, :, :, :]
        valid = valid & am

    mask_val = -torch.finfo(sim.dtype).max
    sim = sim.masked_fill(~valid, mask_val)
    row_empty = ~valid.any(dim = -1)

    if sink_logits is not None:
        s = sink_logits.reshape(1, h, 1, 1).expand(b, h, nq, 1) if sink_logits.ndim == 1 else sink_logits[..., None]
        sim_s = torch.cat((s, sim), dim = -1)
        attn = sim_s.softmax(dim = -1)[..., 1:]
        row_empty = None
    else:
        attn = sim.softmax(dim = -1)

    if kvh < h:
        g = h // kvh
        pattern = 'b hkv j d -> b (g hkv) j d' if gqa_mod_layout else 'b hkv j d -> b (hkv g) j d'
        v_exp = repeat(v, pattern, g = g)
    else:
        v_exp = v

    out = torch.einsum('bhij,bhjd->bhid', attn, v_exp)
    if row_empty is not None:
        out = out.masked_fill(row_empty[..., None], 0.)
    return out

def assert_tensors_close(actuals, expecteds, atol, rtol):
    for idx, (a, e) in enumerate(zip(actuals, expecteds)):
        torch.testing.assert_close(a.float(), e.float(), atol = atol, rtol = rtol, msg = f'tensor #{idx} mismatch')

def sync_device(device):
    if device == 'mps':
        torch.mps.synchronize()
    elif device == 'cuda':
        torch.cuda.synchronize()

# cpu & api tests

def test_layer1_factorization_exact_equivalence():
    torch.manual_seed(0)
    for depth, hdims in [(2, None), (3, None), (4, (40, 24, 16))]:
        for per_head in (True, False):
            for bias, final_bias in [(True, False), (True, True), (False, False)]:
                mlp = LearnedDistanceMLP(
                    dim = 16, heads = 4, depth = depth, hidden_dims = hdims,
                    expansion = 2., activation = 'silu',
                    bias = bias, final_bias = final_bias, per_head = per_head
                ).double()
                q = torch.randn(2, 4, 11, 16, dtype = torch.float64, requires_grad = True)
                k = torch.randn(2, 2, 13, 16, dtype = torch.float64, requires_grad = True)
                qr, kr = clone_for_grad(q, k)

                out_fact = mlp(q, k, backend = 'torch')
                out_naive = naive_mlp_pairwise_ref(qr, kr, mlp)
                torch.testing.assert_close(out_fact, out_naive, atol = 1e-11, rtol = 1e-11)

                g = torch.randn_like(out_fact)
                grads_fact = torch.autograd.grad(out_fact, (q, k, *mlp.parameters()), g)
                grads_naive = torch.autograd.grad(out_naive, (qr, kr, *mlp.parameters()), g)
                for gf, gn in zip(grads_fact, grads_naive):
                    torch.testing.assert_close(gf, gn, atol = 1e-10, rtol = 1e-10)

def test_gradcheck_fp64():
    torch.manual_seed(1)
    mlp = LearnedDistanceMLP(dim = 6, heads = 2, depth = 3, hidden_dims = (8, 6), activation = ('silu', 'gelu'), final_bias = True, per_head = True).double()
    q = torch.randn(1, 2, 4, 6, dtype = torch.float64, requires_grad = True)
    k = torch.randn(1, 2, 5, 6, dtype = torch.float64, requires_grad = True)
    params = tuple(mlp.parameters())

    def fn(q_in, k_in, *ps):
        return mlp(q_in, k_in, backend = 'torch')

    assert torch.autograd.gradcheck(fn, (q, k, *params), eps = 1e-6, atol = 1e-5)

def test_custom_sequential_and_nonfusable_mlp():
    torch.manual_seed(2)
    # 1) Custom nn.Sequential -> automatically recognized as fusable!
    seq = nn.Sequential(
        nn.Linear(16, 32),
        nn.SiLU(),
        nn.Linear(32, 20),
        nn.GELU(),
        nn.Linear(20, 1)
    )
    spec = extract_fusable_mlp(seq)
    assert spec is not None and spec.depth == 3 and spec.hidden_dims == (32, 20) and not spec.per_head

    # 2) Custom ModuleList of per-head nn.Sequentials -> automatically recognized as fusable!
    per_head_seq = nn.ModuleList([
        nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 1, bias = False))
        for _ in range(4)
    ])
    spec_ph = extract_fusable_mlp(per_head_seq)
    assert spec_ph is not None and spec_ph.depth == 2 and spec_ph.per_head and spec_ph.hidden_dims == (24,)

    # 3) Custom non-fusable MLP (contains LayerNorm + custom activation) -> graceful fallback!
    exotic = nn.Sequential(
        nn.Linear(16, 24),
        nn.LayerNorm(24),
        nn.SiLU(),
        nn.Linear(24, 1)
    )
    assert extract_fusable_mlp(exotic) is None

    attend = LearnedDistanceAttend(heads = 4, dim_head = 16, mlp = exotic, causal = True, flash = True)
    q = torch.randn(2, 4, 12, 16, requires_grad = True)
    k = torch.randn(2, 4, 12, 16, requires_grad = True)
    v = torch.randn(2, 4, 12, 16, requires_grad = True)
    out = attend(q, k, v)
    out.sum().backward()
    assert q.grad is not None and all(p.grad is not None for p in attend.parameters())

    # 4) Custom lambda activation -> graceful fallback!
    mlp_custom_act = LearnedDistanceMLP(dim = 16, heads = 4, depth = 2, activation = lambda x: x * torch.sigmoid(2.0 * x))
    assert not mlp_custom_act.is_fusable
    out_p = mlp_custom_act(q.detach(), k.detach())
    assert out_p.shape == (2, 4, 12, 12)

def test_x_transformers_decoder_encoder_cpu():
    torch.manual_seed(3)
    model = TransformerWrapper(
        num_tokens = 64,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_dim_head = 16,
            attn_kv_heads = 2,
            attn_use_rel_proj_pos_bias = True,
            attn_rel_proj_max_dist = 32,
            attn_learned_distance = True,
            attn_learned_distance_depth = 3,
            attn_learned_distance_expansion = 1.5,
            attn_learned_distance_activation = ('silu', 'gelu'),
            attn_flash = True,
        )
    )
    x = torch.randint(0, 64, (2, 16))
    logits = model(x)
    assert logits.shape == (2, 16, 64)
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)

    # Also test Encoder (non-causal) with custom_attend & shared per-head=False
    enc = Encoder(
        dim = 64,
        depth = 2,
        heads = 4,
        attn_dim_head = 16,
        attn_learned_distance = True,
        attn_learned_distance_per_head = False,
        attn_learned_distance_hidden_dims = (24, 12),
    )
    h = torch.randn(2, 12, 64)
    mask = torch.ones(2, 12, dtype = torch.bool)
    mask[0, -3:] = False
    out = enc(h, mask = mask)
    assert out.shape == (2, 12, 64)
    out.sum().backward()

def test_kv_cache_decode_cpu():
    torch.manual_seed(4)
    decoder = Decoder(
        dim = 64,
        depth = 2,
        heads = 4,
        attn_dim_head = 16,
        attn_use_rel_proj_pos_bias = True,
        attn_rel_proj_max_dist = 32,
        attn_learned_distance = True,
        attn_learned_distance_depth = 2,
    )
    x = torch.randn(1, 10, 64)
    full_out = decoder(x)

    _, cache = decoder(x[:, :9], return_hiddens = True)
    step_out = decoder(x[:, 9:], cache = cache)
    torch.testing.assert_close(step_out[:, -1], full_out[:, -1], atol = 1e-5, rtol = 1e-5)

def test_learned_distance_only_allows_inkling_pos_bias():
    from x_transformers.x_transformers import Attention, RotaryEmbedding, PolarEmbedding, AlibiPositionalBias
    from x_transformers.attend import Attend

    for bad_kwargs in (
        dict(rotary_pos_emb = True),
        dict(polar_pos_emb = True),
        dict(rel_pos_bias = True),
        dict(dynamic_pos_bias = True),
        dict(alibi_pos_bias = True),
        dict(attn_data_dependent_alibi = True),
        dict(attn_use_cope = True),
    ):
        with pytest.raises(AssertionError):
            Decoder(dim = 64, depth = 1, heads = 4, attn_learned_distance = True, **bad_kwargs)

    # Inkling rel_proj_pos_bias is allowed (and disables abs_pos_emb automatically)
    dec = Decoder(dim = 64, depth = 1, heads = 4, attn_learned_distance = True, attn_use_rel_proj_pos_bias = True)
    assert dec.disable_abs_pos_emb

    # Direct Attention.forward rejects rotary / polar / rel_pos
    attn = Attention(dim = 64, heads = 4, dim_head = 16, causal = True, learned_distance = True)
    x = torch.randn(1, 8, 64)
    rope = RotaryEmbedding(8)
    freqs, scale = rope(torch.arange(8))
    with pytest.raises(AssertionError):
        attn(x, rotary_pos_emb = (freqs, scale))

    pope = PolarEmbedding(16, heads = 4)
    with pytest.raises(AssertionError):
        attn(x, polar_pos_emb = pope(torch.arange(8)))

    alibi = AlibiPositionalBias(heads = 4, total_heads = 4)
    with pytest.raises(AssertionError):
        attn(x, rel_pos = alibi)

    # Direct Attend.forward rejects rotary / polar when learned_distance_mlp is set
    attend = Attend(heads = 4, causal = True)
    mlp = LearnedDistanceMLP(dim = 16, heads = 4)
    q = torch.randn(1, 4, 8, 16)
    with pytest.raises(AssertionError):
        attend(q, q, q, learned_distance_mlp = mlp, rotary_pos_emb = (freqs, scale))
    with pytest.raises(AssertionError):
        attend(q, q, q, learned_distance_mlp = mlp, polar_pos_emb = pope(torch.arange(8)))

# fused backend tests (MPS & Triton)

AVAILABLE_BACKENDS = [
    *([('mps', 'mps', mps_learned_distance_pairwise, mps_learned_distance_flash_attention)] if HAS_MPS else []),
    *([('triton', 'cuda', triton_learned_distance_pairwise, triton_learned_distance_flash_attention)] if HAS_TRITON and torch.cuda.is_available() else []),
]

@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason = 'requires MPS or CUDA+Triton')
@param('backend_cfg', AVAILABLE_BACKENDS, ids = [b[0] for b in AVAILABLE_BACKENDS])
@param('depth_hdims', [(2, None), (3, None), (4, (48, 32, 24))])
@param('per_head', (True, False))
@param('bias_cfg', [(True, False), (True, True), (False, False)])
@param('negate', (False, True))
def test_fused_pairwise_parity(backend_cfg, depth_hdims, per_head, bias_cfg, negate):
    backend_name, device, _, _ = backend_cfg
    depth, hdims = depth_hdims
    bias, final_bias = bias_cfg

    torch.manual_seed(10)
    b, h, kvh, nq, nk, d = 2, 4, 2, 37, 43, 24
    mlp = LearnedDistanceMLP(
        d, heads = h, depth = depth, hidden_dims = hdims, expansion = 1.5,
        activation = 'silu', bias = bias, final_bias = final_bias, per_head = per_head, negate = negate
    ).to(device)
    mlp_ref = LearnedDistanceMLP(
        d, heads = h, depth = depth, hidden_dims = hdims, expansion = 1.5,
        activation = 'silu', bias = bias, final_bias = final_bias, per_head = per_head, negate = negate
    ).to(device)
    mlp_ref.load_state_dict(mlp.state_dict())

    q = (torch.randn(b, h, nq, d, device = device) * 0.5).requires_grad_(True)
    k = (torch.randn(b, kvh, nk, d, device = device) * 0.5).requires_grad_(True)
    qr, kr = clone_for_grad(q, k)

    out = mlp(q, k, backend = backend_name)
    grad = torch.randn_like(out)
    out.backward(grad)

    ref = naive_mlp_pairwise_ref(qr, kr, mlp_ref)
    ref.backward(grad)
    sync_device(device)

    assert_tensors_close(
        (out, q.grad, k.grad, *(p.grad for p in mlp.parameters())),
        (ref, qr.grad, kr.grad, *(p.grad for p in mlp_ref.parameters())),
        atol = 4e-4, rtol = 2e-3
    )

@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason = 'requires MPS or CUDA+Triton')
@param('backend_cfg', AVAILABLE_BACKENDS, ids = [b[0] for b in AVAILABLE_BACKENDS])
@param('activation', ALL_ACTIVATIONS)
@param('depth', (2, 3))
def test_fused_all_activations(backend_cfg, activation, depth):
    backend_name, device, _, flash_fn = backend_cfg
    torch.manual_seed(17)
    b, h, kvh, nq, nk, d, dv = 2, 4, 2, 21, 25, 24, 32

    mlp = LearnedDistanceMLP(d, heads = h, depth = depth, expansion = 1.5, activation = activation, per_head = True, final_bias = True).to(device)
    mlp_ref = LearnedDistanceMLP(d, heads = h, depth = depth, expansion = 1.5, activation = activation, per_head = True, final_bias = True).to(device)
    mlp_ref.load_state_dict(mlp.state_dict())

    q = (torch.randn(b, h, nq, d, device = device) * 0.4).requires_grad_(True)
    k = (torch.randn(b, kvh, nk, d, device = device) * 0.4).requires_grad_(True)
    v = torch.randn(b, kvh, nk, dv, device = device, requires_grad = True)
    qr, kr, vr = clone_for_grad(q, k, v)

    out = flash_fn(q, k, v, mlp, causal = True, gqa_mod_layout = True)
    g = torch.randn_like(out)
    out.backward(g)

    ref = eager_attention_ref(qr, kr, vr, mlp_ref, causal = True, gqa_mod_layout = True)
    ref.backward(g)
    sync_device(device)

    assert_tensors_close(
        (out, q.grad, k.grad, v.grad, *(p.grad for p in mlp.parameters())),
        (ref, qr.grad, kr.grad, vr.grad, *(p.grad for p in mlp_ref.parameters())),
        atol = 4e-4, rtol = 2e-3
    )

@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason = 'requires MPS or CUDA+Triton')
@param('backend_cfg', AVAILABLE_BACKENDS, ids = [b[0] for b in AVAILABLE_BACKENDS])
@param('dtype,causal', (
    (torch.float32, True),
    (torch.float16, True),
    (torch.bfloat16, True),
    (torch.float32, False),
))
@param('depth', (2, 3))
def test_fused_flash_dtypes(backend_cfg, dtype, depth, causal):
    _, device, _, flash_fn = backend_cfg
    torch.manual_seed(12)
    b, h, kvh, nq, nk, d, dv = 2, 4, 2, 67, 67, 32, 48

    mlp = LearnedDistanceMLP(d, heads = h, depth = depth, expansion = 2., activation = 'silu', per_head = True).to(device)
    mlp_ref = LearnedDistanceMLP(d, heads = h, depth = depth, expansion = 2., activation = 'silu', per_head = True).to(device)
    mlp_ref.load_state_dict(mlp.state_dict())

    q = (torch.randn(b, h, nq, d, device = device, dtype = dtype) * 0.5).requires_grad_(True)
    k = (torch.randn(b, kvh, nk, d, device = device, dtype = dtype) * 0.5).requires_grad_(True)
    v = torch.randn(b, kvh, nk, dv, device = device, dtype = dtype, requires_grad = True)
    qr, kr, vr = clone_for_grad(q, k, v, dtype = torch.float32)

    out = flash_fn(q, k, v, mlp, causal = causal, gqa_mod_layout = True)
    g = torch.randn_like(out)
    out.backward(g)

    ref = eager_attention_ref(qr, kr, vr, mlp_ref, causal = causal, gqa_mod_layout = True)
    ref.backward(g.float())
    sync_device(device)

    atol, rtol = DTYPE_TOLS[dtype]
    assert_tensors_close(
        (out, q.grad, k.grad, v.grad),
        (ref, qr.grad, kr.grad, vr.grad),
        atol = atol, rtol = rtol
    )
    assert_tensors_close(
        tuple(p.grad for p in mlp.parameters()),
        tuple(p.grad for p in mlp_ref.parameters()),
        atol = atol * 4., rtol = rtol * 2.
    )

@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason = 'requires MPS or CUDA+Triton')
@param('backend_cfg', AVAILABLE_BACKENDS, ids = [b[0] for b in AVAILABLE_BACKENDS])
@param('depth', (2, 3))
@param('shape_cfg', (
    (4, 1, 48, 48, 32, 32, 64, True),    # MQA
    (4, 2, 35, 59, 29, 43, 51, False),   # cross-attn + odd non-square dims + grouped GQA
    (4, 2, 1, 45, 32, 32, 64, True),     # single-token KV decode
    (2, 2, 32, 32, 32, 256, 48, True),   # dim_v = 256
    (2, 2, 32, 32, 64, 64, 192, True),   # large H1 = 192 (multi-chunk)
    (4, 2, 0, 16, 32, 32, 48, True),     # empty q
    (4, 2, 16, 0, 32, 32, 48, True),     # empty k
))
def test_fused_flash_shapes_and_edge_cases(backend_cfg, depth, shape_cfg):
    _, device, _, flash_fn = backend_cfg
    heads, kv_heads, q_len, k_len, dim_qk, dim_v, h1, gqa_mod = shape_cfg
    torch.manual_seed(13)

    hdims = (h1,) if depth == 2 else (h1, max(16, h1 // 2))
    mlp = LearnedDistanceMLP(dim_qk, heads = heads, hidden_dims = hdims, activation = 'silu', per_head = (kv_heads == heads or gqa_mod)).to(device)
    mlp_ref = LearnedDistanceMLP(dim_qk, heads = heads, hidden_dims = hdims, activation = 'silu', per_head = mlp.per_head).to(device)
    mlp_ref.load_state_dict(mlp.state_dict())

    q = (torch.randn(2, heads, q_len, dim_qk, device = device) * 0.5).requires_grad_(True)
    k = (torch.randn(2, kv_heads, k_len, dim_qk, device = device) * 0.5).requires_grad_(True)
    v = torch.randn(2, kv_heads, k_len, dim_v, device = device, requires_grad = True)
    qr, kr, vr = clone_for_grad(q, k, v)
    g = torch.randn(2, heads, q_len, dim_v, device = device)

    causal = (q_len == k_len and q_len > 1)
    out = flash_fn(q, k, v, mlp, causal = causal, gqa_mod_layout = gqa_mod)
    out.backward(g)
    sync_device(device)

    if q_len == 0 or k_len == 0:
        assert out.shape == (2, heads, q_len, dim_v)
        assert (out == 0).all()
        assert all(torch.isfinite(t.grad).all() and (t.grad == 0).all() for t in (q, k, v, *mlp.parameters()))
        return

    ref = eager_attention_ref(qr, kr, vr, mlp_ref, causal = causal, gqa_mod_layout = gqa_mod)
    ref.backward(g)
    sync_device(device)

    assert_tensors_close(
        (out, q.grad, k.grad, v.grad, *(p.grad for p in mlp.parameters())),
        (ref, qr.grad, kr.grad, vr.grad, *(p.grad for p in mlp_ref.parameters())),
        atol = 5e-4, rtol = 2e-3
    )

@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason = 'requires MPS or CUDA+Triton')
@param('backend_cfg', AVAILABLE_BACKENDS, ids = [b[0] for b in AVAILABLE_BACKENDS])
@param('depth', (2, 3, 4))
@param('feature_cfg', ('mask_sink_clamp_bias', 'window_4d_mask_per_query_sink', 'custom_sequential_auto_fuse'))
def test_fused_flash_features(backend_cfg, depth, feature_cfg):
    _, device, _, flash_fn = backend_cfg
    torch.manual_seed(14)
    b, h, kvh, n, d, dv = 2, 4, 2, 48, 24, 32
    q = (torch.randn(b, h, n, d, device = device) * 0.5).requires_grad_(True)
    k = (torch.randn(b, kvh, n, d, device = device) * 0.5).requires_grad_(True)
    v = torch.randn(b, kvh, n, dv, device = device, requires_grad = True)
    qr, kr, vr = clone_for_grad(q, k, v)
    g = torch.randn(b, h, n, dv, device = device)

    if feature_cfg == 'custom_sequential_auto_fuse':
        layers = [nn.Linear(d, 36), nn.SiLU()]
        for _ in range(depth - 2):
            layers += [nn.Linear(36, 36), nn.GELU()]
        layers += [nn.Linear(36, 1)]
        seq = nn.Sequential(*layers).to(device)
        seq_ref = nn.Sequential(*[
            nn.Linear(l.in_features, l.out_features, bias = l.bias is not None) if isinstance(l, nn.Linear) else type(l)()
            for l in layers
        ]).to(device)
        seq_ref.load_state_dict(seq.state_dict())

        mlp_wrap = LearnedDistanceMLP(d, mlp = seq)
        mlp_wrap_ref = LearnedDistanceMLP(d, mlp = seq_ref)

        out = flash_fn(q, k, v, seq, causal = True, gqa_mod_layout = True)
        out.backward(g)
        ref = eager_attention_ref(qr, kr, vr, mlp_wrap_ref, causal = True, gqa_mod_layout = True)
        ref.backward(g)
        sync_device(device)

        assert_tensors_close(
            (out, q.grad, k.grad, v.grad, *(p.grad for p in seq.parameters())),
            (ref, qr.grad, kr.grad, vr.grad, *(p.grad for p in seq_ref.parameters())),
            atol = 5e-4, rtol = 2e-3
        )
        return

    hdims = (36,) if depth == 2 else ((36, 28) if depth == 3 else (36, 28, 20))
    acts = ('silu',) if depth == 2 else (('silu', 'gelu') if depth == 3 else ('silu', 'gelu', 'mish'))
    mlp = LearnedDistanceMLP(d, heads = h, hidden_dims = hdims, activation = acts, per_head = True, final_bias = True, negate = (depth == 3)).to(device)
    mlp_ref = LearnedDistanceMLP(d, heads = h, hidden_dims = hdims, activation = acts, per_head = True, final_bias = True, negate = (depth == 3)).to(device)
    mlp_ref.load_state_dict(mlp.state_dict())

    if feature_cfg == 'mask_sink_clamp_bias':
        k_mask = torch.ones(b, n, device = device, dtype = torch.bool)
        k_mask[0, 30:] = False
        k_mask[1, :] = False  # entirely masked batch row
        sink = torch.randn(h, device = device, requires_grad = True)
        sink_r = sink.detach().clone().requires_grad_(True)
        bias = torch.randn(1, h, n, n, device = device, requires_grad = True)
        bias_r = bias.detach().clone().requires_grad_(True)

        out = flash_fn(
            q, k, v, mlp,
            causal = True, scale = 0.75, key_mask = k_mask, attn_bias = bias,
            softclamp_value = 12., sink_logits = sink, gqa_mod_layout = True
        )
        out.backward(g)
        ref = eager_attention_ref(
            qr, kr, vr, mlp_ref,
            causal = True, scale = 0.75, key_mask = k_mask, attn_bias = bias_r,
            softclamp_value = 12., sink_logits = sink_r, gqa_mod_layout = True
        )
        ref.backward(g)
        sync_device(device)

        assert_tensors_close(
            (out, q.grad, k.grad, v.grad, sink.grad, bias.grad, *(p.grad for p in mlp.parameters())),
            (ref, qr.grad, kr.grad, vr.grad, sink_r.grad, bias_r.grad, *(p.grad for p in mlp_ref.parameters())),
            atol = 5e-4, rtol = 2e-3
        )
    else:  # window_4d_mask_per_query_sink
        m4 = torch.rand(b, h, n, n, device = device) > 0.25
        m4[:, :, :, 0] = True
        sink = torch.randn(b, h, n, device = device, requires_grad = True)
        sink_r = sink.detach().clone().requires_grad_(True)
        bias = torch.randn(b, h, n, n, device = device, requires_grad = True)
        bias_r = bias.detach().clone().requires_grad_(True)

        out = flash_fn(
            q, k, v, mlp,
            causal = True, window_size = 17, attn_mask = m4, attn_bias = bias,
            sink_logits = sink, gqa_mod_layout = True
        )
        out.backward(g)
        ref = eager_attention_ref(
            qr, kr, vr, mlp_ref,
            causal = True, window_size = 17, attn_mask = m4, attn_bias = bias_r,
            sink_logits = sink_r, gqa_mod_layout = True
        )
        ref.backward(g)
        sync_device(device)

        assert_tensors_close(
            (out, q.grad, k.grad, v.grad, sink.grad, bias.grad, *(p.grad for p in mlp.parameters())),
            (ref, qr.grad, kr.grad, vr.grad, sink_r.grad, bias_r.grad, *(p.grad for p in mlp_ref.parameters())),
            atol = 5e-4, rtol = 2e-3
        )

@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason = 'requires MPS or CUDA+Triton')
@param('backend_cfg', AVAILABLE_BACKENDS, ids = [b[0] for b in AVAILABLE_BACKENDS])
@param('depth', (2, 3))
@param('causal', (False, True))
@param('prefix_kv', (0, 3))
def test_fused_flash_inkling_rel_proj_pos_bias(backend_cfg, depth, causal, prefix_kv):
    from x_transformers.attend.flash_utils import materialize_rel_proj_bias

    _, device, _, flash_fn = backend_cfg
    torch.manual_seed(14)
    b, h, kvh, nq, nk, d, dv, r, max_dist = 2, 4, 2, 29, 37, 24, 32, 8, 24

    mlp = LearnedDistanceMLP(d, heads = h, depth = depth, expansion = 1.5, per_head = True).to(device)
    mlp_ref = LearnedDistanceMLP(d, heads = h, depth = depth, expansion = 1.5, per_head = True).to(device)
    mlp_ref.load_state_dict(mlp.state_dict())

    q = (torch.randn(b, h, nq, d, device = device) * 0.5).requires_grad_(True)
    k = (torch.randn(b, kvh, nk, d, device = device) * 0.5).requires_grad_(True)
    v = (torch.randn(b, kvh, nk, dv, device = device) * 0.5).requires_grad_(True)
    rel_w = (torch.randn(b, h, nq, r, device = device) * 0.3).requires_grad_(True)
    rel_bank = (torch.randn(r, max_dist, device = device) * 0.3).requires_grad_(True)
    g = torch.randn(b, h, nq, dv, device = device)
    qr, kr, vr, rwr, rbr = clone_for_grad(q, k, v, rel_w, rel_bank)

    out = flash_fn(
        q, k, v, mlp,
        causal = causal,
        softclamp_value = 25.,
        rel_proj_pos_bias = (rel_w, rel_bank),
        pos_emb_prefix_kv = prefix_kv,
        gqa_mod_layout = True,
    )
    out.backward(g)

    mat_bias = materialize_rel_proj_bias((rwr, rbr), nq, nk, prefix_kv)
    ref = eager_attention_ref(
        qr, kr, vr, mlp_ref,
        causal = causal,
        attn_bias = mat_bias,
        softclamp_value = 25.,
        gqa_mod_layout = True,
    )
    ref.backward(g)
    sync_device(device)

    assert_tensors_close(
        (out, q.grad, k.grad, v.grad, rel_w.grad, rel_bank.grad, *(p.grad for p in mlp.parameters())),
        (ref, qr.grad, kr.grad, vr.grad, rwr.grad, rbr.grad, *(p.grad for p in mlp_ref.parameters())),
        atol = 5e-4, rtol = 2e-3
    )

@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason = 'requires MPS or CUDA+Triton')
@param('backend_cfg', AVAILABLE_BACKENDS, ids = [b[0] for b in AVAILABLE_BACKENDS])
@param('depth', (2, 3))
def test_fused_e2e_transformer_wrapper_and_dispatch(backend_cfg, depth, monkeypatch):
    backend_name, device, _, _ = backend_cfg
    import x_transformers.attend.attend as attend_mod
    from x_transformers.x_transformers import RelativeProjPositionalBias

    torch.manual_seed(15)
    decoder_kwargs = dict(
        dim = 128,
        depth = 2,
        heads = 4,
        attn_dim_head = 32,
        attn_kv_heads = 2,
        attn_use_rel_proj_pos_bias = True,
        attn_rel_proj_max_dist = 32,
        attn_add_zero_kv = True,
        attn_head_learned_sink = True,
        attn_softclamp_logits = True,
        attn_logit_softclamp_value = 20.,
        attn_learned_distance = True,
        attn_learned_distance_depth = depth,
        attn_learned_distance_expansion = 1.5,
        attn_learned_distance_activation = 'silu',
        verbose = False,
    )

    flash_model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 64,
        attn_layers = Decoder(attn_flash = True, **decoder_kwargs)
    ).to(device)

    eager_model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 64,
        attn_layers = Decoder(attn_flash = False, **decoder_kwargs)
    ).to(device)
    eager_model.load_state_dict(flash_model.state_dict())

    tokens = torch.randint(0, 128, (2, 36), device = device)
    grad_out = torch.randn(2, 36, 128, device = device)

    # Verify BOTH fused MLP flash kernel AND fused Inkling rel_proj_pos_bias are used (zero O(N^2) materialization)
    called = {'count': 0}
    orig_fn = attend_mod.mps_learned_distance_flash_attention if backend_name == 'mps' else attend_mod.triton_learned_distance_flash_attention

    def spy_flash(*args, **kwargs):
        called['count'] += 1
        assert kwargs.get('rel_proj_pos_bias') is not None, 'expected fused rel_proj_pos_bias to be passed to flash kernel'
        return orig_fn(*args, **kwargs)

    def forbid_eager(*args, **kwargs):
        raise AssertionError('unexpected fallback to eager learned_distance_pairwise when flash=True!')

    def forbid_materialize_rel_proj(*args, **kwargs):
        raise AssertionError('unexpected eager materialization of RelativeProjPositionalBias when flash=True!')

    with monkeypatch.context() as mp:
        mp.setattr(attend_mod, 'mps_learned_distance_flash_attention' if backend_name == 'mps' else 'triton_learned_distance_flash_attention', spy_flash)
        mp.setattr(attend_mod, 'learned_distance_pairwise', forbid_eager)
        mp.setattr(RelativeProjPositionalBias, 'forward', forbid_materialize_rel_proj)
        logits_flash = flash_model(tokens)
        logits_flash.backward(grad_out)

    assert called['count'] == 2, f'expected 2 fused flash calls (one per layer), got {called["count"]}'

    with use_distance_backend('torch'):
        logits_eager = eager_model(tokens)
        logits_eager.backward(grad_out)

    sync_device(device)
    torch.testing.assert_close(logits_flash, logits_eager, atol = 5e-4, rtol = 2e-3)
    for (n1, p1), (n2, p2) in zip(flash_model.named_parameters(), eager_model.named_parameters()):
        assert p1.grad is not None and p2.grad is not None, f'missing grad for {n1}'
        torch.testing.assert_close(p1.grad, p2.grad, atol = 1e-3, rtol = 5e-3, msg = f'grad mismatch on {n1}')

    # Verify KV-cached autoregressive decode with fused Inkling bias + learned distance
    with torch.no_grad():
        flash_model.eval()
        full_logits = flash_model(tokens[:, :16])
        _, cache = flash_model(tokens[:, :15], return_intermediates = True)
        step_logits = flash_model(tokens[:, 15:16], cache = cache)
        torch.testing.assert_close(step_logits[:, -1], full_logits[:, -1], atol = 5e-4, rtol = 2e-3)

@pytest.mark.skipif(not (HAS_TRITON and torch.cuda.is_available()), reason = 'requires CUDA + Triton')
@param('depth', (2, 3))
def test_triton_flash_dropout_runs_and_gradients_finite(depth):
    torch.manual_seed(16)
    device = 'cuda'
    b, h, kvh, n, d, dv = 2, 4, 2, 48, 32, 32
    mlp = LearnedDistanceMLP(d, heads = h, depth = depth, expansion = 2., activation = 'silu').to(device)
    q = torch.randn(b, h, n, d, device = device, requires_grad = True)
    k = torch.randn(b, kvh, n, d, device = device, requires_grad = True)
    v = torch.randn(b, kvh, n, dv, device = device, requires_grad = True)

    out1 = triton_learned_distance_flash_attention(q, k, v, mlp, causal = True, dropout_p = 0.2, gqa_mod_layout = True)
    out2 = triton_learned_distance_flash_attention(q, k, v, mlp, causal = True, dropout_p = 0.2, gqa_mod_layout = True)
    assert not torch.allclose(out1, out2)
    out1.sum().backward()
    torch.cuda.synchronize()
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v, *mlp.parameters()))

@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason = 'requires MPS or CUDA+Triton')
@param('backend_cfg', AVAILABLE_BACKENDS, ids = [b[0] for b in AVAILABLE_BACKENDS])
@param('cog_signed', (True, [0, 2]))
def test_learned_distance_cog_signed(backend_cfg, cog_signed):
    _, device, _, _ = backend_cfg
    torch.manual_seed(17)
    b, h, kvh, n, d = 2, 4, 2, 24, 16
    q = torch.randn(b, h, n, d, device = device, requires_grad = True)
    k = torch.randn(b, kvh, n, d, device = device, requires_grad = True)
    v = torch.randn(b, kvh, n, d, device = device, requires_grad = True)
    qr, kr, vr = clone_for_grad(q, k, v)
    g = torch.randn_like(q)

    kw = dict(dim_head = d, heads = h, causal = True, depth = 2, hidden_dim = 16, cog_signed = cog_signed, head_learned_sink = True)
    m_flash = LearnedDistanceAttend(flash = True, **kw).to(device)
    m_eager = LearnedDistanceAttend(flash = False, **kw).to(device)
    m_eager.load_state_dict(m_flash.state_dict())

    out = m_flash(q, k, v)
    out.backward(g)
    ref = m_eager(qr, kr, vr)
    ref.backward(g)
    sync_device(device)

    assert_tensors_close(
        (out, q.grad, k.grad, v.grad, *(p.grad for p in m_flash.parameters())),
        (ref, qr.grad, kr.grad, vr.grad, *(p.grad for p in m_eager.parameters())),
        atol = 3e-4, rtol = 2e-3
    )
