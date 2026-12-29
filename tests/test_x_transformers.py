import pytest
param = pytest.mark.parametrize

import torch
from torch import nn
from torch.nn import Module
import torch.nn.functional as F

from einops import rearrange, reduce, einsum
from torch_einops_utils import trainable_parameters

from x_transformers.x_transformers import (
    XTransformer,
    ViTransformerWrapper,
    TransformerWrapper,
    Encoder,
    Decoder,
    LinearNoBias,
    AttentionLayers,
    Attention,
    Attend,
    RotaryEmbedding,
    apply_rotary_pos_emb,
    disable_autocast
)

from x_transformers.neo_mlp import (
    NeoMLP
)

from x_transformers.multi_input import MultiInputTransformerWrapper

def exists(v):
    return v is not None

def with_seed(seed):
    def decorator(fn):
        def inner(*args, **kwargs):
            torch.manual_seed(seed)
            return fn(*args, **kwargs)
        return inner
    return decorator

def assert_all_grads_finite(target):
    tensors = trainable_parameters(target) if isinstance(target, Module) else target
    assert all(exists(t.grad) and torch.isfinite(t.grad).all() for t in tensors)

def test_disable_autocast_uses_tensor_device():
    @disable_autocast
    def matrix_multiply(x, y):
        return x @ y

    x = torch.randn(4, 4)

    with torch.autocast('cpu', dtype = torch.bfloat16):
        out = matrix_multiply(x, x)

    assert out.dtype == torch.float32

@pytest.mark.skipif(
    not hasattr(torch, 'xpu') or not torch.xpu.is_available(),
    reason = 'XPU is not available'
)
def test_flash_attention_on_xpu():
    q = torch.randn(2, 4, 8, 16, device = 'xpu')
    out, _ = Attend(flash = True)(q, q, q)

    assert out.device.type == 'xpu'
    assert out.shape == q.shape
    assert torch.isfinite(out).all()

def test_readme():
    model = XTransformer(
        dim = 64,
        enc_num_tokens = 128,
        enc_depth = 2,
        enc_heads = 4,
        enc_max_seq_len = 32,
        dec_num_tokens = 128,
        dec_depth = 2,
        dec_heads = 4,
        dec_max_seq_len = 32,
        tie_token_emb = True
    )

    src = torch.randint(0, 128, (1, 32))
    src_mask = torch.ones_like(src).bool()
    tgt = torch.randint(0, 128, (1, 32))

    loss = model(src, tgt, mask = src_mask)
    loss.backward()

@param('image_size', (16, (16, 24), (24, 16)))
@param('patch_size', (4, (4, 8)))
def test_vision_transformer(image_size, patch_size):
    model = ViTransformerWrapper(
        image_size = image_size,
        patch_size = patch_size,
        num_classes = 3,
        attn_layers = Encoder(dim = 16, depth = 1, heads = 2)
    )

    h, w = model.image_size
    ph, pw = model.patch_size
    nh, nw = model.patch_grid

    logits, embeds = model(torch.randn(2, 3, h, w), return_logits_and_embeddings = True)
    assert embeds.shape == (2, nh * nw, 16) and logits.shape == (2, 3)

    # smaller input slices 2d pos emb independently

    smaller_embeds = model(torch.randn(2, 3, h - ph, w - pw), return_embeddings = True)
    assert smaller_embeds.shape == (2, (nh - 1) * (nw - 1), 16)

    (smaller_embeds * torch.randn_like(smaller_embeds)).sum().backward()
    pos_grad = rearrange(model.pos_embedding.grad, '1 (h w) d -> h w d', h = nh, w = nw)
    assert (pos_grad[-1, :] == 0).all() and (pos_grad[:, -1] == 0).all()

    if h != w:
        with pytest.raises(AssertionError):
            model(torch.randn(2, 3, w, h))

    with pytest.raises(AssertionError):
        model(torch.randn(2, 3, h - 1, w))

    with pytest.raises(AssertionError):
        ViTransformerWrapper(image_size = (h + 1, w), patch_size = patch_size, attn_layers = Encoder(dim = 16, depth = 1, heads = 2))

def test_kv_cache():
    torch.manual_seed(0)

    model = TransformerWrapper(
        num_tokens = 20000,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 8,
            depth = 2,
            heads = 4,
            cross_attend = True
        )
    )

    model.eval()

    prompts = torch.zeros((2, 16))
    context = torch.randn(2, 8, 8)

    logits, cache = model(
        prompts,
        context = context,
        return_intermediates = True
    )

    sampled = logits[:, -1].argmax(dim = -1, keepdim = True)
    prompts = torch.cat((prompts, sampled), dim = -1)

    next_logits = model(prompts, context = context)
    next_logits_with_cache = model(prompts, context = context, cache = cache)

    assert torch.allclose(next_logits[:, -1], next_logits_with_cache[:, -1], atol = 1e-5)

def test_cope():
    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 8,
            depth = 2,
            heads = 4,
            attn_use_cope = True
        )
    )

    seq = torch.randint(0, 256, (1, 1024))
    logits = model(seq)

def test_adaptive_layernorm():
    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            dim_condition = 96,
            depth = 2,
            heads = 4,
            use_adaptive_layernorm = True,
            use_adaptive_layerscale = True
        )
    )

    x = torch.randint(0, 128, (2, 32))
    condition = torch.randn(2, 96)

    model(x, condition = condition)

def test_adaptive_rmsnorm():
    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            dim_condition = 96,
            use_adaptive_rmsnorm = True,
            adaptive_condition_mlp = True
        )
    )

    x = torch.randint(0, 128, (2, 32))
    condition = torch.randn(2, 96)

    model(x, condition = condition)

def test_attn_softclamp_logits():
    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            dim_condition = 96,
            depth = 2,
            heads = 4,
            attn_softclamp_logits = True,
        )
    )

    x = torch.randint(0, 128, (1, 32))

    model(x)

def test_multiple_input_embeds():
    model = MultiInputTransformerWrapper(
        num_tokens = dict(
            note = 128,
            pitch = 32,
            tone = 16
        ),
        max_seq_len = 32,
        return_only_embed = True,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    x = dict(
        note = torch.randint(0, 128, (2, 32)),
        pitch = torch.randint(0, 32, (2, 32)),
        tone = torch.randint(0, 16, (2, 32))
    )

    embed = model(x)

    assert embed.shape == (2, 32, 64)

def test_average_pool_embed():
    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        num_memory_tokens = 2,
        average_pool_embed = True,
        attn_layers = Encoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    x = torch.randint(0, 128, (2, 32))
    mask = torch.randint(0, 2, (2, 32)).bool()

    logits = model(x, mask = mask)

    assert logits.shape == (2, 128)

@param('num_cls_tokens', (1, 2))
def test_cls_token(num_cls_tokens):
    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        num_memory_tokens = 2,
        use_cls_token = True,
        num_cls_tokens=num_cls_tokens,
        attn_layers = Encoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    x = torch.randint(0, 128, (2, 32))
    mask = torch.randint(0, 2, (2, 32)).bool()

    logits = model(x, mask = mask)

    if num_cls_tokens == 1:
        expected_shape = (2, 128)
    else:
        expected_shape = (2, num_cls_tokens, 128)

    assert logits.shape == expected_shape

def test_squeeze_logit_dim_one():
    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        logits_dim = 1,
        average_pool_embed = True,
        squeeze_out_last_dim = True,
        attn_layers = Encoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    x = torch.randint(0, 128, (2, 32))
    mask = torch.randint(0, 2, (2, 32)).bool()

    logits = model(x, mask = mask)

    assert logits.shape == (2,)

@param('depth', (4, 5))
def test_unet_skip(depth):

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Encoder(
            dim = 32,
            depth = depth,
            heads = 4,
            unet_skips = True
        )
    )

    x = torch.randint(0, 128, (2, 32))
    mask = torch.randint(0, 2, (2, 32)).bool()

    model(x, mask = mask)

@param('depth, block_kwargs', (
    (2, dict(cross_attend = True)),
    (4, dict(cross_attend = True)),
    (5, dict(cross_attend = True)),
    (2, dict(macaron = True)),
    (4, dict(macaron = True)),
    (5, dict(macaron = True)),
    (None, dict(custom_layers = ('a', 'f'))),
    (None, dict(custom_layers = ('a', 'f', 'a', 'f'))),
    (3, dict(custom_layers = ('a', 'f', 'a', 'f'))),
    (3, dict(sandwich_coef = 2)),
    (1, dict(par_ratio = 2))
))
def test_unet_skip_block_sizes(depth, block_kwargs):
    attn_layers = AttentionLayers(dim = 16, depth = depth, heads = 2, unet_skips = True, **block_kwargs)

    x = torch.randn(1, 8, 16)
    context = x if attn_layers.cross_attend else None

    assert attn_layers(x, context = context).shape == x.shape

    for ind, skip_combine in enumerate(attn_layers.skip_combines):
        assert skip_combine is None or skip_combine.prev_layer_ind < ind

def test_recycling():
    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        recycling = True,
        train_max_recycle_steps = 3,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    x = torch.randint(0, 128, (2, 32))

    logits = model(x)

    model.eval()

    eval_logits = model(x, recycle_steps = 3)

def test_mos():
    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        mixture_of_softmax = True,
        attn_layers = Decoder(
            dim = 32,
            depth = 2,
            heads = 4
        )
    )

    x = torch.randint(0, 128, (2, 32))

    logits = model(x)

    model.eval()

    eval_logits = model(x)

@param('attn_one_kv_head', (True, False))
@param('attn_qk_norm_dim_scale', (False, True))
@param('attn_flash', (False, True))
@param('attn_l2_distance_antipodal', (False, True))
def test_l2_distance(attn_one_kv_head, attn_qk_norm_dim_scale, attn_flash, attn_l2_distance_antipodal):

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_qk_norm = True,
            attn_qk_norm_dim_scale = attn_qk_norm_dim_scale,
            attn_l2_distance = True,
            attn_l2_distance_antipodal = attn_l2_distance_antipodal,
            attn_one_kv_head = attn_one_kv_head,
            attn_flash = attn_flash,
        )
    )

    x = torch.randint(0, 128, (1, 32))

    model(x)

@param('antipodal', (False, True))
def test_l2_distance_flash_parity(antipodal):
    from x_transformers.attend import Attend

    torch.manual_seed(0)
    q = torch.randn(2, 4, 32, 24, requires_grad = True)
    k = torch.randn(2, 4, 32, 24, requires_grad = True)
    v = torch.randn(2, 4, 32, 24, requires_grad = True)

    eager = Attend(l2_distance = True, l2_distance_antipodal = antipodal, causal = True, flash = False)
    flash = Attend(l2_distance = True, l2_distance_antipodal = antipodal, causal = True, flash = True)

    out_e, _ = eager(q, k, v)
    dq_e, dk_e, dv_e = torch.autograd.grad(out_e.square().sum(), (q, k, v))

    out_f, _ = flash(q, k, v)
    dq_f, dk_f, dv_f = torch.autograd.grad(out_f.square().sum(), (q, k, v))

    assert torch.allclose(out_f, out_e, atol = 1e-5, rtol = 1e-5)
    assert torch.allclose(dq_f, dq_e, atol = 1e-4, rtol = 1e-4)
    assert torch.allclose(dk_f, dk_e, atol = 1e-4, rtol = 1e-4)
    assert torch.allclose(dv_f, dv_e, atol = 1e-4, rtol = 1e-4)

@param('hyperbolic_mode', ('minkowski', 'geodesic', 'antipodal'))
@param('attn_one_kv_head', (True, False))
@param('attn_flash', (False, True))
def test_hyperbolic(hyperbolic_mode, attn_one_kv_head, attn_flash):
    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 128,
        attn_layers = Decoder(
            dim = 128,
            depth = 2,
            heads = 4,
            rotary_pos_emb = True,
            attn_flash = attn_flash,
            attn_one_kv_head = attn_one_kv_head,
            attn_hyperbolic = hyperbolic_mode == 'minkowski',
            attn_hyperbolic_geodesic = hyperbolic_mode == 'geodesic',
            attn_hyperbolic_antipodal = hyperbolic_mode == 'antipodal',
        )
    )

    x = torch.randint(0, 256, (1, 64))

    model(x)

@param('hyperbolic_mode', ('minkowski', 'geodesic', 'antipodal'))
def test_hyperbolic_learned_curvature(hyperbolic_mode):
    from x_transformers import HyperbolicAttend

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 64,
        attn_layers = Decoder(
            dim = 128,
            depth = 2,
            heads = 4,
            rotary_pos_emb = True,
            attn_hyperbolic_geodesic = hyperbolic_mode == 'geodesic',
            attn_hyperbolic_antipodal = hyperbolic_mode == 'antipodal',
            attn_hyperbolic_curvature = 0.75,
            attn_hyperbolic_learned_curvature = True,
        )
    )

    attends = [layer.attend for _, layer, _ in model.attn_layers.layers if isinstance(layer, Attention)]
    assert len(attends) == 2

    for attend in attends:
        assert isinstance(attend, HyperbolicAttend)
        assert attend.geodesic is (hyperbolic_mode == 'geodesic')
        assert attend.antipodal is (hyperbolic_mode == 'antipodal')
        assert attend.raw_curvature is not None
        assert attend.raw_curvature.shape == (4,)
        assert torch.allclose(attend.get_curvature(), torch.full((4,), 0.75), atol = 1e-6)

    x = torch.randint(0, 256, (2, 32))
    logits = model(x)
    logits.sum().backward()

    for attend in attends:
        assert attend.raw_curvature.grad is not None
        assert torch.isfinite(attend.raw_curvature.grad).all()
        assert attend.raw_curvature.grad.abs().sum() > 0

    model.zero_grad()
    with torch.no_grad():
        attends[0].raw_curvature.fill_(-100.)
        assert (attends[0].get_curvature() >= 0.).all()

    logits_flat = model(x)
    logits_flat.sum().backward()
    assert torch.isfinite(attends[0].raw_curvature.grad).all()

def test_hyperbolic_zero_curvature_is_euclidean():
    from x_transformers import HyperbolicAttend
    from x_transformers.attend import Attend
    from x_transformers.attend.flash_utils import ANTIPODAL_EPS
    from x_transformers.spaces import (
        euclidean_dist,
        qk_l2_dist_squared,
        qk_minkowski_sim,
        qk_minkowski_geodesic_sim,
        qk_antipodal_euclidean_sim,
        qk_antipodal_minkowski_sim
    )

    torch.manual_seed(0)
    q = torch.randn(2, 4, 24, 32, requires_grad = True)
    k = torch.randn(2, 4, 24, 32, requires_grad = True)
    v = torch.randn(2, 4, 24, 32, requires_grad = True)

    assert torch.allclose(qk_minkowski_sim(q, k, 0.), -0.5 * qk_l2_dist_squared(q, k), atol = 1e-5, rtol = 1e-5)
    assert torch.allclose(qk_minkowski_geodesic_sim(q, k, 0.), -euclidean_dist(q, k, eps = ANTIPODAL_EPS), atol = 1e-5, rtol = 1e-5)
    assert torch.allclose(qk_antipodal_minkowski_sim(q, k, 0.), qk_antipodal_euclidean_sim(q, k), atol = 1e-5, rtol = 1e-5)

    scale = 32 ** -0.5
    euclid = Attend(l2_distance = True, causal = True, scale = scale)
    mink = HyperbolicAttend(heads = 4, dim_head = 32, antipodal = False, curvature = 0., causal = True, scale = 2. * scale)

    out_e, _ = euclid(q, k, v)
    dq_e, dk_e, dv_e = torch.autograd.grad(out_e.square().sum(), (q, k, v))

    out_m = mink(q, k, v)
    dq_m, dk_m, dv_m = torch.autograd.grad(out_m.square().sum(), (q, k, v))

    assert torch.allclose(out_m, out_e, atol = 1e-6, rtol = 1e-6)
    assert torch.allclose(dq_m, dq_e, atol = 1e-5, rtol = 1e-5)
    assert torch.allclose(dk_m, dk_e, atol = 1e-5, rtol = 1e-5)
    assert torch.allclose(dv_m, dv_e, atol = 1e-5, rtol = 1e-5)

    geod_m = HyperbolicAttend(heads = 4, dim_head = 32, geodesic = True, curvature = 0., causal = True)
    sim_euc = -euclidean_dist(q, k, eps = ANTIPODAL_EPS) * (2. ** 0.5)
    causal_mask = torch.ones((24, 24), dtype = torch.bool).triu(1)
    attn_euc = sim_euc.masked_fill(causal_mask, -torch.finfo(sim_euc.dtype).max).softmax(dim = -1)
    out_ge = einsum(attn_euc, v, 'b h i j, b h j d -> b h i d')
    dq_ge, dk_ge, dv_ge = torch.autograd.grad(out_ge.square().sum(), (q, k, v))

    out_gm = geod_m(q, k, v)
    dq_gm, dk_gm, dv_gm = torch.autograd.grad(out_gm.square().sum(), (q, k, v))
    assert torch.allclose(out_gm, out_ge, atol = 1e-6, rtol = 1e-6)
    assert torch.allclose(dq_gm, dq_ge, atol = 1e-5, rtol = 1e-5)
    assert torch.allclose(dk_gm, dk_ge, atol = 1e-5, rtol = 1e-5)
    assert torch.allclose(dv_gm, dv_ge, atol = 1e-5, rtol = 1e-5)

    for mink_kw in (dict(minkowski_geodesic = True), dict(minkowski_antipodal = True)):
        c_zero = torch.zeros(4, requires_grad = True)
        out_z, _ = Attend(causal = True, flash = False)(q, k, v, minkowski_curvature = c_zero, **mink_kw)
        dc_z, = torch.autograd.grad(out_z.square().sum(), (c_zero,))
        assert torch.isfinite(dc_z).all() and dc_z.abs().sum() > 0

    anti_e = Attend(l2_distance_antipodal = True, causal = True)
    anti_m = HyperbolicAttend(heads = 4, dim_head = 32, antipodal = True, curvature = 0., causal = True)

    out_ae, _ = anti_e(q, k, v)
    dq_ae, dk_ae, dv_ae = torch.autograd.grad(out_ae.square().sum(), (q, k, v))

    out_am = anti_m(q, k, v)
    dq_am, dk_am, dv_am = torch.autograd.grad(out_am.square().sum(), (q, k, v))

    assert torch.allclose(out_am, out_ae, atol = 1e-6, rtol = 1e-6)
    assert torch.allclose(dq_am, dq_ae, atol = 1e-5, rtol = 1e-5)
    assert torch.allclose(dk_am, dk_ae, atol = 1e-5, rtol = 1e-5)
    assert torch.allclose(dv_am, dv_ae, atol = 1e-5, rtol = 1e-5)

def test_custom_attend_hyperbolic():
    from x_transformers import HyperbolicAttend

    attend = HyperbolicAttend(heads = 4, dim_head = 32, antipodal = True, learned_curvature = True)

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 64,
        attn_layers = Decoder(
            dim = 128,
            depth = 2,
            heads = 4,
            attn_dim_head = 32,
            rotary_pos_emb = True,
            attn_custom_attend = attend
        )
    )

    attends = [layer.attend for _, layer, _ in model.attn_layers.layers if isinstance(layer, Attention)]
    assert attends[0] is not attends[1] and attends[0] is not attend
    assert attends[0].raw_curvature is not attends[1].raw_curvature

    x = torch.randint(0, 256, (2, 32))
    logits = model(x)
    logits.sum().backward()

    assert all(a.raw_curvature.grad is not None for a in attends)

def test_custom_attend_fisher_rao():
    from einops import einsum
    from x_transformers.attend import create_causal_mask

    class FisherRaoAttend(Module):
        def __init__(self, heads):
            super().__init__()
            self.scale = nn.Parameter(torch.full((1, heads, 1, 1), 4.))

        def forward(self, q, k, v, causal = False, **kwargs):
            q, k = (F.rms_norm(t, (t.shape[-1],)) for t in (q, k))
            q, k = (t.softmax(dim = -1).clamp(min = 1e-5).sqrt() for t in (q, k))

            fidelity = einsum(q, k, 'b h i d, b h j d -> b h i j').clamp(max = 1. - 1e-5)
            sim = -2. * fidelity.acos() * self.scale

            if causal:
                i, j = sim.shape[-2:]
                causal_mask = create_causal_mask(i, j, device = q.device)
                sim = sim.masked_fill(causal_mask, -torch.finfo(sim.dtype).max)

            attn = sim.softmax(dim = -1)
            return einsum(attn, v, 'b h i j, b h j d -> b h i d')

    attend = FisherRaoAttend(heads = 4)

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 64,
        attn_layers = Decoder(
            dim = 128,
            depth = 2,
            heads = 4,
            attn_dim_head = 32,
            attn_custom_attend = attend
        )
    )

    attends = [layer.attend for _, layer, _ in model.attn_layers.layers if isinstance(layer, Attention)]
    assert attends[0] is not attends[1] and attends[0] is not attend
    assert attends[0].scale is not attends[1].scale

    x = torch.randint(0, 256, (2, 32))
    logits = model(x)
    logits.sum().backward()

    assert all(a.scale.grad is not None for a in attends)

def test_reinject_input():

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        recycling = True,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            reinject_input = True
        )
    )

    x = torch.randint(0, 128, (1, 32))

    model(x)

@param('learned_value_residual_mix', (False, True))
def test_value_residual(
    learned_value_residual_mix: bool
):

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            add_value_residual = True,
            learned_value_residual_mix = learned_value_residual_mix
        )
    )

    x = torch.randint(0, 128, (2, 32))

    model(x)

def test_value_residual_with_gqa():

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 128,
            depth = 4,
            heads = 8,
            attn_kv_heads = 2,
            add_value_residual = True
        )
    )

    model.eval()

    x = torch.randint(0, 256, (2, 12))

    logits = model(x)

    # cached decoding matches the full forward

    seq_logits, cache = model(x[:, :8], return_intermediates = True)
    all_seq_logits = [seq_logits[:, -1:]]

    for i in range(8, 12):
        seq_logits, cache = model(x[:, :(i + 1)], cache = cache, return_intermediates = True)
        all_seq_logits.append(seq_logits[:, -1:])

    seq_logits = torch.cat(all_seq_logits, dim = 1)

    assert torch.allclose(seq_logits, logits[:, 7:], atol = 1e-5)

@param('has_num_mem_kv', (False, True))
def test_forgetting_transformer(
    has_num_mem_kv: bool
):

    model = TransformerWrapper(
        num_tokens = 20000,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 128,
            depth = 6,
            heads = 8,
            attn_num_mem_kv = 1 if has_num_mem_kv else 0,
            attn_data_dependent_alibi = True
        )
    )

    x = torch.randint(0, 20000, (2, 1024))

    embed = model(x)

def test_neo_mlp():

    mlp = NeoMLP(
        dim_in = 5,
        dim_out = 7,
        dim_hidden = 16,
        depth = 5,
        dim_model = 64,
    )

    x = torch.randn(3, 5)

    out = mlp(x)
    assert out.shape == (3, 7)

@param('flash', (True, False))
def test_custom_alibi(flash: bool):

    model = TransformerWrapper(
        num_tokens = 20_000,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 512,
            depth = 2,
            heads = 8,
            alibi_pos_bias = True,
            attn_flash = flash
        )
    )

    x = torch.randint(0, 20000, (2, 4))

    pos = torch.tensor([[0, 1, 2, 4], [1, 3, 5, 7]])

    logits = model(x, pos = pos)

@param('rotary_xpos', (True, False))
def test_custom_rotary_pos_emb(rotary_xpos):
    from einops import repeat

    model = TransformerWrapper(
        num_tokens = 20_000,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 512,
            depth = 2,
            heads = 8,
            rotary_pos_emb = True,
            rotary_xpos = rotary_xpos
        )
    )

    x = torch.randint(0, 20000, (4, 4))

    pos = repeat(torch.arange(0, 4), "n -> b n", b=4)

    logits1 = model(x, pos = pos)
    logits2 = model(x)
    assert torch.allclose(logits1, logits2)

@param('rot_dim', (16, 8))
def test_apply_rotary_pos_emb_inverse(rot_dim):
    rotary = RotaryEmbedding(rot_dim)
    freqs, _ = rotary(torch.arange(7))

    x = torch.randn(2, 3, 7, 16)

    rotated = apply_rotary_pos_emb(x, freqs)
    derotated = apply_rotary_pos_emb(rotated, freqs, inverse = True)

    assert torch.allclose(derotated, x, atol = 1e-4)
    assert torch.allclose(rotated[..., rot_dim:], x[..., rot_dim:])

def test_qkvo_rope_matches_manual():
    torch.manual_seed(0)

    dim, seq_len = 32, 8

    attn = Attention(
        dim = dim,
        dim_head = dim,
        heads = 1,
        causal = True,
        qkvo_rope = True
    )

    rotary = RotaryEmbedding(dim)
    freqs, _ = rotary(torch.arange(seq_len))

    x = torch.randn(2, seq_len, dim)

    out = attn(x, rotary_pos_emb = (freqs, None))

    q = attn.split_q_heads(attn.to_q(x))
    k = attn.split_k_heads(attn.to_k(x))
    v = attn.split_v_heads(attn.to_v(x))

    q = apply_rotary_pos_emb(q, freqs)
    k = apply_rotary_pos_emb(k, freqs)
    v = apply_rotary_pos_emb(v, freqs)

    expected, _ = attn.attend(q, k, v, causal = True)
    expected = apply_rotary_pos_emb(expected, freqs, inverse = True)
    expected = attn.merge_heads(expected)

    assert torch.allclose(out, expected, atol = 1e-5)

def test_qkvo_rope_cache():
    model = TransformerWrapper(
        num_tokens = 200,
        max_seq_len = 64,
        attn_layers = Decoder(
            dim = 32,
            depth = 2,
            heads = 4,
            rotary_pos_emb = True,
            qkvo_rope = True
        )
    )

    x = torch.randint(0, 200, (2, 5))

    out_parallel = model(x)

    out1, cache = model(x[:, :3], return_intermediates = True)
    out2, cache = model(x[:, 3:4], cache = cache, return_intermediates = True, input_not_include_cache = True)
    out3 = model(x[:, 4:5], cache = cache, input_not_include_cache = True)

    out_seq = torch.cat((out1, out2, out3), dim = 1)

    assert torch.allclose(out_parallel, out_seq, atol = 1e-5)

def test_qkvo_rope_leaves_memory_values_unrotated():
    torch.manual_seed(0)

    dim, seq_len, num_mem_kv = 16, 5, 2

    attn = Attention(
        dim = dim,
        dim_head = dim,
        heads = 1,
        causal = True,
        qkvo_rope = True,
        num_mem_kv = num_mem_kv
    )

    for parameter in attn.to_v.parameters():
        nn.init.zeros_(parameter)

    rotary = RotaryEmbedding(dim)
    freqs, _ = rotary(torch.arange(seq_len))
    x = torch.randn(2, seq_len, dim)

    out = attn(x, rotary_pos_emb = (freqs, None))

    q = apply_rotary_pos_emb(attn.split_q_heads(attn.to_q(x)), freqs)
    k = apply_rotary_pos_emb(attn.split_k_heads(attn.to_k(x)), freqs)
    v = apply_rotary_pos_emb(attn.split_v_heads(attn.to_v(x)), freqs)
    k = torch.cat((attn.mem_k.unsqueeze(0).expand(x.shape[0], -1, -1, -1), k), dim = -2)
    v = torch.cat((attn.mem_v.unsqueeze(0).expand(x.shape[0], -1, -1, -1), v), dim = -2)

    _, intermediates = attn.attend(q, k, v, causal = True)
    weights = intermediates.post_softmax_attn
    mem_out = torch.einsum('b h i j, b h j d -> b h i d', weights[..., :num_mem_kv], v[..., :num_mem_kv, :])
    content_out = torch.einsum('b h i j, b h j d -> b h i d', weights[..., num_mem_kv:], v[..., num_mem_kv:, :])
    content_out = apply_rotary_pos_emb(content_out, freqs, inverse = True)
    expected = attn.merge_heads(mem_out + content_out)

    assert mem_out.abs().max() > 0
    assert torch.allclose(out, expected, atol = 1e-5)

    rotated_memory = attn.merge_heads(apply_rotary_pos_emb(mem_out, freqs, inverse = True) + content_out)
    assert not torch.allclose(out, rotated_memory, atol = 1e-3)

    model = TransformerWrapper(
        num_tokens = 40,
        max_seq_len = 16,
        attn_layers = Decoder(
            dim = 32,
            depth = 2,
            heads = 4,
            rotary_pos_emb = True,
            qkvo_rope = True,
            attn_num_mem_kv = 2
        )
    ).eval()

    tokens = torch.randint(0, 40, (2, 6))
    full = model(tokens)
    first, cache = model(tokens[:, :4], return_intermediates = True)
    second, cache = model(tokens[:, 4:5], cache = cache, return_intermediates = True, input_not_include_cache = True)
    third = model(tokens[:, 5:], cache = cache, input_not_include_cache = True)
    cached = torch.cat((first, second, third), dim = 1)

    assert torch.allclose(full, cached, atol = 1e-5)

@param('flash', (True, False))
def test_custom_alibi_across_heads(flash: bool):
    model = Decoder(
        dim = 512,
        depth = 2,
        heads = 2,
        alibi_pos_bias = True,
        rel_pos_kwargs = dict(
            slopes = [1, 1]
        ),
        attn_flash = flash
    )

    x = torch.randn(2, 4, 512)

    pos = torch.tensor([
        [[0, 1, 2, 4], [1, 3, 5, 7]],
        [[2, 3, 4, 5], [6, 8, 9, 10]]
    ])

    embed = model(x, pos = pos)

@param('embedder_type', ('embedding', 'none', 'custom'))
def test_embedder(embedder_type):
    num_tokens = 20000
    dim = 128
    token_emb_kwargs = {}

    if embedder_type == 'embedding':
        embedder = nn.Embedding(num_tokens, dim)
    elif embedder_type == 'none':
        embedder = None
    else:
        class CustomEmbedder(Module):
            """
            Made up embedder that sums two embeddings. Just to check if we can pass additional input to the embedder's
            forward pass without breaking the model.
            """
            def __init__(self, num_tokens, dim):
                super().__init__()
                self.embed_x = nn.Embedding(num_tokens, dim)
                self.embed_y = nn.Embedding(num_tokens, dim)

            def forward(self, x, y):
                return self.embed_x(x) + self.embed_y(y)

            def init_(self):
                pass

        embedder = CustomEmbedder(num_tokens, dim)
        token_emb_kwargs['y'] = torch.randint(0, num_tokens, (2, 1024))

    model = TransformerWrapper(
        num_tokens = num_tokens,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = dim,
            depth = 6,
            heads = 8,
        ),
        token_emb = embedder,
    )

    x = torch.randint(0, 20000, (2, 1024))

    output = model(x, token_emb_kwargs=token_emb_kwargs)
    assert output.shape == (2, 1024, 20000)


@param("to_logits", ('linear', 'none', 'pointer'))
def test_to_logits(to_logits):
    num_tokens = 20000
    dim = 128

    to_logits_kwargs = {}

    if to_logits == 'linear':
        logit_mapper = LinearNoBias(dim, num_tokens)
    elif to_logits == 'none':
        logit_mapper = None
    else:
        class PointerNetworkLogits(Module):
            def __init__(self, dim):
                super().__init__()
                self.proj_to_pointers = nn.Linear(dim, dim)

            def forward(self, model_embeddings, input_embeddings):
                pointers = self.proj_to_pointers(model_embeddings)
                logits = torch.matmul(pointers, input_embeddings.permute(0, 2, 1))
                return logits

        logit_mapper = PointerNetworkLogits(dim)
        to_logits_kwargs['input_embeddings'] = torch.randn(2, 20000, dim)

    model = TransformerWrapper(
        num_tokens = num_tokens,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = dim,
            depth = 6,
            heads = 8,
        ),
        to_logits = logit_mapper,
    )

    x = torch.randint(0, num_tokens, (2, 1024))

    output = model(x, to_logits_kwargs=to_logits_kwargs)

    assert output.shape == (2, 1024, 20000)

def test_laser():
    model = TransformerWrapper(
        num_tokens = 20000,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 128,
            depth = 6,
            heads = 8,
            attn_laser = True
        )
    )

    x = torch.randint(0, 20000, (2, 1024))

    model(x)

@param('self_attn_custom_pos', (True, False))
@param('cross_attn_rotary', (True, False))
@param('qkvo_rope', (True, False))
def test_cross_attn_rotary(
    self_attn_custom_pos: bool,
    cross_attn_rotary: bool,
    qkvo_rope: bool
):

    x = torch.randn((1, 64, 256))
    mask = torch.ones((1, 64)).bool()
    context = torch.randn((1, 128, 512))
    context_mask = torch.ones((1, 128)).bool()

    model = Encoder(
        dim = 256,
        depth = 4,
        heads = 4,
        rotary_pos_emb = True,
        qkvo_rope = qkvo_rope,
        cross_attend = True,
        cross_attn_dim_context = 512
    )

    pos = torch.arange(64) if self_attn_custom_pos else None
    context_pos = torch.arange(128) if cross_attn_rotary else None

    embed = model(
        x = x,
        mask = mask,
        context = context,
        pos = pos,
        context_pos = context_pos,
        context_mask = context_mask
    )

@param('qkv_receive_diff_residuals', (False, True))
def test_hyper_connections(qkv_receive_diff_residuals):

    model = TransformerWrapper(
        num_tokens = 20000,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 128,
            depth = 6,
            heads = 8,
            num_residual_streams = 8, # 8 dynamic hyper connection residual streams
            qkv_receive_diff_residuals = qkv_receive_diff_residuals
        )
    )

    x = torch.randint(0, 20000, (2, 1024))

    model(x)

@param('qkv_receive_diff_residuals', (False, True))
def test_gated_multi_residual(qkv_receive_diff_residuals):

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 512,
            depth = 6,
            heads = 8,
            gated_multi_residual = True,
            qkv_receive_diff_residuals = qkv_receive_diff_residuals,
            num_residual_streams = 2,
            residual_fn_kwargs = dict(read_gate_rank = 16)
        )
    )

    x = torch.randint(0, 256, (2, 128))

    logits = model(x)
    logits.sum().backward()

@param('hybrid_axial_dim', (1, 4))
def test_hybrid(hybrid_axial_dim):
    from torch.nn import GRU

    dec = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 32,
            depth = 2,
            heads = 4,
            attn_dim_head = 16,
            attn_hybrid_fold_axial_dim = hybrid_axial_dim,
            attn_hybrid_module = GRU(32, 16 * 4, batch_first = True)
        )
    )

    x = torch.randint(0, 128, (2, 32))

    embed = dec(x)

    enc = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Encoder(
            dim = 32,
            depth = 2,
            heads = 4,
            attn_dim_head = 16,
            attn_hybrid_fold_axial_dim = hybrid_axial_dim,
            attn_hybrid_module = GRU(32, 16 * 2, batch_first = True, bidirectional = True)
        )
    )

    mask = torch.randint(0, 2, (2, 32)).bool()
    embed = enc(x, mask = mask)

def test_hybrid_cache():
    from torch.nn import GRU

    model = TransformerWrapper(
        num_tokens = 20000,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 128,
            depth = 6,
            heads = 8,
            attn_dim_head = 64,
            attn_hybrid_fold_axial_dim = 1,
            attn_hybrid_module = GRU(128, 64 * 8, batch_first = True)
        )
    )

    x = torch.randint(0, 20000, (2, 4))

    # parallel

    out_parallel = model(x)

    # sequential

    x_without_last = x[:, :-1]

    out1, cache = model(x_without_last, return_intermediates = True)
    out2 = model(x, cache = cache)

    out_seq = torch.cat((out1, out2), dim = 1)

    assert torch.allclose(out_parallel, out_seq, atol = 1e-5)

def test_caching_when_inputs_not_include_past():

    from torch.nn import GRU

    model = TransformerWrapper(
        num_tokens = 20000,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 128,
            depth = 6,
            heads = 8,
            attn_dim_head = 64,
            rotary_pos_emb = True,
            attn_hybrid_fold_axial_dim = 1,
            attn_hybrid_module = GRU(128, 64 * 8, batch_first = True)
        )
    )

    x = torch.randint(0, 20000, (2, 4))

    out_parallel = model(x)

    x1, x2, x3 = x[:, :2], x[:, 2:3], x[:, 3:4]

    out1, cache = model(x1, return_intermediates = True)
    out2, cache = model(x2, cache = cache, return_intermediates = True, input_not_include_cache = True)
    out3, cache = model(x3, cache = cache, return_intermediates = True, input_not_include_cache = True)

    out_seq = torch.cat((out1, out2, out3), dim = 1)

    assert torch.allclose(out_parallel, out_seq, atol = 1e-5)

def test_caching_when_inputs_not_include_past_continuous():

    from torch.nn import GRU
    from x_transformers.continuous import ContinuousTransformerWrapper

    model = ContinuousTransformerWrapper(
        dim_in = 77,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 128,
            depth = 6,
            heads = 8,
            attn_dim_head = 64,
            rotary_pos_emb = False,
            attn_hybrid_fold_axial_dim = 1,
            attn_hybrid_module = GRU(128, 64 * 8, batch_first = True)
        )
    )

    x = torch.randn(1, 4, 77)

    out_parallel = model(x)

    x1, x2, x3 = x[:, :2], x[:, 2:3], x[:, 3:4]

    out1, cache = model(x1, return_intermediates = True)
    out2, cache = model(x2, cache = cache, return_intermediates = True, input_not_include_cache = True)
    out3, cache = model(x3, cache = cache, return_intermediates = True, input_not_include_cache = True)

    out_seq = torch.cat((out1, out2, out3), dim = 1)

    assert torch.allclose(out_parallel, out_seq, atol = 1e-5)

def test_multi_latent_attention():
    model = TransformerWrapper(
        num_tokens = 20000,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 128,
            depth = 6,
            heads = 8,
            attn_use_latent_q = True,
            attn_dim_latent_q = 128,
            attn_use_latent_kv = True,
            attn_dim_latent_kv = 128,
            attn_latent_rope_subheads = 4,
            rotary_pos_emb = False
        )
    )

    x = torch.randint(0, 20000, (2, 1024))

    model(x)

@param('num_residual_streams', (1, 4))
@param('integrate_layers', (False, True))
def test_lime(
    num_residual_streams,
    integrate_layers
):
    model = TransformerWrapper(
        num_tokens = 20000,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 128,
            depth = 6,
            heads = 8,
            num_residual_streams = num_residual_streams,
            integrate_layers = integrate_layers
        )
    )

    x = torch.randint(0, 20000, (2, 1024))

    model(x)

@param('backward_ar_loss_weight', (1., 0.5))
@param('goal_suffix', (False, True))
@param('pred_distance', (False, True))
@param('variable_len', (False, True))
def test_belief_state_wrapper(
    backward_ar_loss_weight,
    goal_suffix,
    pred_distance,
    variable_len
):
    from x_transformers.belief_state_wrapper import BeliefStateWrapper

    forward_model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            rotary_pos_emb = True
        )
    )

    backward_model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            rotary_pos_emb = True
        )
    )

    model = BeliefStateWrapper(
        forward_decoder = forward_model,
        backward_decoder = backward_model,
        backward_ar_loss_weight = backward_ar_loss_weight,
        pred_distance = pred_distance
    )

    seq = torch.randint(0, 128, (2, 16))

    lens = None

    if variable_len:
        lens = torch.randint(4, 16, (2,))

    loss = model(seq, lens = lens) # backwards happen automatically
    loss.backward()

    suffix = None
    if goal_suffix:
        suffix = torch.randint(0, 128, (2, 2))

    sampled = model.generate_with_suffix_cond(seq[:, :1], 16, suffix = suffix)
    assert sampled.shape == (2, 16)

def test_dynamic_tanh():
    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            use_dynamic_tanh = True,
            dynamic_tanh_init_alpha = 1.5
        )
    )

    x = torch.randint(0, 128, (2, 32))

    model(x)

@param('var_length', (False, True))
def test_entropy_based_tokenizer(
    var_length
):
    from x_transformers.entropy_based_tokenizer import EntropyBasedTokenizer

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 64,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_dim_head = 16,
        )
    )

    tokenizer = EntropyBasedTokenizer(model, entropy_threshold = 4.5)

    seq = torch.randint(0, 128, (2, 64))

    lens = None
    if var_length:
        lens = torch.randint(32, 48, (2,))

    segmented_seq = tokenizer(seq, lens, return_segmented_seq = True)

    assert len(segmented_seq) == seq.shape[0]

    tokenizer(seq[0]) # able to handle without batch dim

def test_entropy_based_tokenizer_max_token_len():
    from x_transformers.entropy_based_tokenizer import EntropyBasedTokenizer

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_dim_head = 16,
        )
    )

    tokenizer = EntropyBasedTokenizer(
        model,
        entropy_threshold = 100,
        max_token_size = 4
    )

    seq = torch.randint(0, 128, (1, 16,))
    lens = torch.tensor([14])

    token_lengths = tokenizer(seq, lens = lens)

    assert token_lengths.amax().item() <= 4
    assert token_lengths.sum().item() == 14

def test_custom_ff_activation():

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_dim_head = 16,
            ff_custom_activation = nn.Sigmoid()
        )
    )

    seq = torch.randint(0, 128, (2, 32))

    logits = model(seq)

    assert logits.shape == (2, 32, 128)

def test_ff_deep_embed():

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        ff_deep_embed = True,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            rotary_pos_emb = True,
        )
    )

    seq = torch.randint(0, 128, (2, 32))

    logits = model(seq)

    assert logits.shape == (2, 32, 128)

@param('probabilistic', (False, True))
@param('cache_kv', (False, True))
@param('rollout_steps', (1, 4))
@param('pass_lens', (False, True))
def test_continuous(
    probabilistic,
    cache_kv,
    rollout_steps,
    pass_lens
):
    from x_transformers import (
        ContinuousTransformerWrapper,
        Decoder,
        ContinuousAutoregressiveWrapper
    )

    model = ContinuousTransformerWrapper(
        dim_in = 32,
        dim_out = 32,
        max_seq_len = 64,
        probabilistic = probabilistic,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    # wrap it with the continuous autoregressive wrapper

    model = ContinuousAutoregressiveWrapper(model)

    # mock data

    x = torch.randn((2, 16, 32))
    mask = torch.ones(2, 16).bool() if not pass_lens else None
    lens = torch.tensor([16, 10]) if pass_lens else None

    # train on a lot of data above

    loss = model(x, mask = mask, lens = lens, rollout_steps = rollout_steps)
    loss.backward()

    # then generate

    start_emb = torch.randn(1, 32)
    generated = model.generate(start_emb, 17, cache_kv = cache_kv) # (17, 32)
    assert generated.shape == (17, 32)

@param('add_continuous_pred_head', (False, True))
def test_autoregressive_wrapper(
    add_continuous_pred_head
):

    from x_transformers import AutoregressiveWrapper

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        add_continuous_pred_head = add_continuous_pred_head,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
        )
    )

    x = torch.randint(0, 128, (2, 32))

    wrapper = AutoregressiveWrapper(model)
    loss = wrapper(x)

    loss.backward()

def test_autoregressive_wrapper_mask_prob_and_mask_id():
    from x_transformers import AutoregressiveWrapper

    model = TransformerWrapper(
        num_tokens = 257,
        max_seq_len = 64,
        attn_layers = Decoder(dim = 64, depth = 2, heads = 4, rotary_pos_emb = True)
    )

    x = torch.randint(0, 256, (2, 32))

    wrapper = AutoregressiveWrapper(model, mask_prob = 0.25, mask_id = 256)
    wrapper(x).backward()

    # eval mode should not apply mask_prob
    wrapper.eval()
    unmasked = AutoregressiveWrapper(model, mask_prob = 0.).eval()

    with torch.no_grad():
        assert torch.allclose(wrapper(x), unmasked(x), atol = 1e-6)

def test_prepend_embed():

    from x_transformers import AutoregressiveWrapper

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 64,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    model = AutoregressiveWrapper(model)

    x = torch.randint(0, 128, (2, 10))
    prepend_embeds = torch.randn(2, 3, 64)
    prepend_mask = torch.randint(0, 2, (2, 3)).bool()

    loss = model(x, prepend_mask = prepend_mask, prepend_embeds = prepend_embeds)
    loss.backward()

    sample = model.generate(
        prompts = x[:, :1],
        seq_len = 16,
        temperature = 0.,
        prepend_embeds = prepend_embeds,
        prepend_mask = prepend_mask,
        cache_kv = True,
    )

    sample_no_cache = model.generate(
        prompts = x[:, :1],
        seq_len = 16,
        temperature = 0.,
        prepend_embeds = prepend_embeds,
        prepend_mask = prepend_mask,
        cache_kv = False,
    )

    assert torch.allclose(sample, sample_no_cache)

def add_attn_pool():

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_pool = True,
        num_pooled_tokens =  3,
        attn_layers = Decoder(
            dim = 512,
            depth = 12,
            heads = 8
        ),
    )

    x = torch.randint(0, 256, (1, 10))

    logits, intermediates = model(x, return_intermediates = True)

    assert intermediates.attn_pooled_tokens.shape[1] == 3

@param('keep_buffer_on_cpu', (False, True))
def test_up(
    keep_buffer_on_cpu
):
    from x_transformers.up_wrapper import UniversalPretrainWrapper

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_pool = True,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        ),
    )

    up_wrapper = UniversalPretrainWrapper(
        model,
        seq_len = 16,
        keep_buffer_on_cpu = keep_buffer_on_cpu
    )

    loss = up_wrapper()
    loss.backward()

@param('stochastic', (False, True))
def test_beam_search(stochastic):
    from x_transformers import TransformerWrapper, Decoder, AutoregressiveWrapper

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 512,
            depth = 12,
            heads = 8
        ),
    )

    x = torch.randint(0, 256, (2, 10))

    wrapper = AutoregressiveWrapper(model)

    generated = wrapper.beam_search(x[:, :1], 10, beams = 4, stochastic = stochastic)

    assert generated.shape == (2, 10)

    beams, scores = wrapper.beam_search(x[:, :1], 10, beams = 4, return_beams_and_scores = True, stochastic = stochastic)

    assert beams.shape == (4, 2, 10)
    assert scores.shape == (4, 2)

    # unbatched prompt + single-step sorting

    single_beams, single_scores = wrapper.beam_search(x[0, :1], 1, beams = 4, return_beams_and_scores = True, stochastic = stochastic)

    assert single_beams.shape == (4, 1) and single_scores.shape == (4,)
    assert (single_scores[:-1] >= single_scores[1:]).all()

    # eos completion, score preservation, prompt-eos immunity, and early stopping

    probs = torch.tensor([[0.05, 0.45, 0.49, 0.01], [0.60, 0.01, 0.38, 0.01], [0.30, 0.68, 0.01, 0.01], [0.25] * 4])

    class TransitionModel(Module):
        max_seq_len, can_cache_kv, add_continuous_pred_head = 16, False, False
        def forward(self, x, **kwargs):
            return probs[x].log(), None

    eos_wrapper = AutoregressiveWrapper(TransitionModel(), pad_value = 3)
    prompts = torch.tensor([[0, 1], [0, 2]])
    expected = torch.tensor([[[0, 3, 3], [1, 0, 3]], [[2, 1, 0], [0, 3, 3]]])

    for seq_len in (2, 8):
        eos_beams, eos_scores = eos_wrapper.beam_search(
            prompts, seq_len, beams = 2, eos_token = 0,
            stochastic = stochastic, filter_logits_fn = 'top_k', filter_kwargs = dict(k = 2),
            return_beams_and_scores = True
        )
        second = 0.38 * 0.68 * (0.60 if seq_len > 2 else 1.)
        assert torch.equal(eos_beams, expected[..., :seq_len])
        assert torch.allclose(eos_scores, torch.tensor([[0.60, 0.68 * 0.60], [second, 0.30]]).log())

    if stochastic:
        st_beams, st_scores = eos_wrapper.beam_search(prompts, 5, beams = 2, eos_token = 0, stochastic = True, return_beams_and_scores = True)
        assert (st_scores[0] >= st_scores[1]).all()
        for b in range(2):
            for k in range(2):
                seq = st_beams[k, b].tolist()
                end = seq.index(0) + 1 if 0 in seq else len(seq)
                assert all(tok == 3 for tok in seq[end:])
                states = [prompts[b, -1].item(), *seq[:end]]
                expected_score = sum(probs[s, t].log().item() for s, t in zip(states, states[1:]))
                assert torch.isclose(st_scores[k, b], torch.tensor(expected_score))

@param('use_eos', (False, True))
def test_beam_search_kv_cache_parity(use_eos):
    from x_transformers import TransformerWrapper, Decoder, AutoregressiveWrapper

    torch.manual_seed(0)

    model = TransformerWrapper(
        num_tokens = 11,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 16,
            depth = 2,
            heads = 2,
            rotary_pos_emb = True
        )
    ).eval()

    wrapper = AutoregressiveWrapper(model, pad_value = 10)
    prompts = torch.tensor([[1, 2, 3], [4, 5, 6]])

    first_log_probs = model(prompts)[0, -1].log_softmax(dim = -1)
    eos_token = first_log_probs.argmax().item() if use_eos else None
    kwargs = dict(seq_len = 5, beams = 3, eos_token = eos_token)

    uncached_beams, uncached_scores = wrapper.beam_search(prompts, cache_kv = False, return_beams_and_scores = True, **kwargs)
    cached_beams, cached_scores = wrapper.beam_search(prompts, cache_kv = True, return_beams_and_scores = True, **kwargs)
    unrestricted_beams, unrestricted_scores = wrapper.beam_search(prompts, restrict_to_max_seq_len = False, return_beams_and_scores = True, **kwargs)

    assert torch.equal(cached_beams, uncached_beams)
    assert torch.allclose(cached_scores, uncached_scores, atol = 1e-5)

    assert torch.equal(unrestricted_beams, uncached_beams)
    assert torch.allclose(unrestricted_scores, uncached_scores, atol = 1e-5)

    if use_eos:
        assert torch.equal(wrapper.beam_search(prompts, **kwargs), cached_beams[0])
        assert cached_beams[0, 0, 0] == eos_token and (cached_beams[0, 0, 1:] == wrapper.pad_value).all()
        assert torch.allclose(cached_scores[0, 0], first_log_probs[eos_token], atol = 1e-5)

@param('cache_kv', (False, True))
@param('per_layer', (False, True))
def test_beam_search_batched_cross_attention(cache_kv, per_layer):
    from x_transformers import AutoregressiveWrapper

    torch.manual_seed(0)

    model = TransformerWrapper(
        num_tokens = 11,
        max_seq_len = 32,
        attn_layers = Decoder(dim = 16, depth = 2, heads = 2, cross_attend = True)
    )

    wrapper = AutoregressiveWrapper(model)
    prompts = torch.tensor([[1, 2], [3, 4]])
    context = torch.randn(2, 5, 16)
    mask = torch.arange(5) < torch.tensor([[2], [4]])

    def search(rows, use_cache):
        return wrapper.beam_search(
            prompts[rows], seq_len = 4, beams = 3,
            context = (context[rows], context[rows, :3]) if per_layer else context[rows],
            context_mask = (mask[rows], None) if per_layer else mask[rows],
            cache_kv = use_cache, return_beams_and_scores = True
        )

    beams, scores = search(slice(None), cache_kv)

    for index in range(len(prompts)):
        expected_beams, expected_scores = search(slice(index, index + 1), False)
        assert torch.equal(beams[:, index], expected_beams[:, 0])
        torch.testing.assert_close(scores[:, index], expected_scores[:, 0])

@param('cache_kv', (False, True))
def test_beam_search_variable_prompt_lens(cache_kv):
    from x_transformers import TransformerWrapper, Decoder, AutoregressiveWrapper

    torch.manual_seed(0)

    model = TransformerWrapper(
        num_tokens = 11,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 16,
            depth = 2,
            heads = 2,
            rotary_pos_emb = True
        )
    )

    wrapper = AutoregressiveWrapper(model)

    prompts = torch.tensor([[1, 2, 3], [4, 5, 0]])
    prompt_lens = torch.tensor([3, 2])

    beams, scores = wrapper.beam_search(
        prompts,
        seq_len = 5,
        beams = 3,
        prompt_lens = prompt_lens,
        cache_kv = cache_kv,
        return_beams_and_scores = True
    )

    assert beams.shape == (3, 2, 5)

    # each padded prompt should decode the same as when given alone

    for i, (prompt, prompt_len) in enumerate(zip(prompts, prompt_lens)):
        single_beams, single_scores = wrapper.beam_search(
            prompt[None, :prompt_len],
            seq_len = 5,
            beams = 3,
            cache_kv = cache_kv,
            return_beams_and_scores = True
        )

        assert torch.equal(beams[:, i], single_beams[:, 0])
        assert torch.allclose(scores[:, i], single_scores[:, 0], atol = 1e-5)

def test_generate_unrestricted_max_seq_len():
    from x_transformers import AutoregressiveWrapper

    model = TransformerWrapper(
        num_tokens = 11,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 16,
            depth = 2,
            heads = 2,
            rotary_pos_emb = True
        )
    )

    wrapper = AutoregressiveWrapper(model)
    prompts = torch.tensor([[1, 2, 3], [4, 5, 6]])

    restricted = wrapper.generate(prompts, seq_len = 5, temperature = 0.)
    unrestricted = wrapper.generate(prompts, seq_len = 5, temperature = 0., restrict_to_max_seq_len = False)

    assert torch.equal(unrestricted, restricted)

@param('wrap_amateur', (False, True))
def test_contrastive_decoding(wrap_amateur):
    from x_transformers import AutoregressiveWrapper

    def create_model():
        return TransformerWrapper(
            num_tokens = 11,
            max_seq_len = 32,
            attn_layers = Decoder(
                dim = 16,
                depth = 2,
                heads = 2,
                rotary_pos_emb = True
            )
        )

    wrapper = AutoregressiveWrapper(create_model())

    amateur = create_model()

    if wrap_amateur:
        amateur = AutoregressiveWrapper(amateur)

    prompts = torch.tensor([[1, 2, 3], [4, 5, 6]])

    cached = wrapper.generate(prompts, seq_len = 5, temperature = 0., amateur_model = amateur)
    uncached = wrapper.generate(prompts, seq_len = 5, temperature = 0., amateur_model = amateur, cache_kv = False)

    assert cached.shape == (2, 5)
    assert torch.equal(cached, uncached)


@param('num_pooled_tokens', (1, 3))
@param('attn_pool_depth', (1, 3))
def test_attn_pooler(
    num_pooled_tokens,
    attn_pool_depth
):

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_pool = True,
        num_pooled_tokens =  num_pooled_tokens,
        attn_pool_depth = attn_pool_depth,
        dim_pooled_tokens = 77,
        attn_layers = Encoder(
            dim = 512,
            depth = 12,
            heads = 8,
            attn_value_rmsnorm = True
        ),
    )

    x = torch.randint(0, 256, (2, 10))

    out = model(x)

    assert out.shape == (2, num_pooled_tokens, 77)

@pytest.mark.parametrize('shift_tokens', (1, 2, (0, 1, 0, 1)))
def test_shift_tokens_ignores_padding(shift_tokens):
    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Encoder(
            dim = 64,
            depth = 2,
            heads = 4,
            shift_tokens = shift_tokens
        )
    ).eval()

    x = torch.randint(0, 256, (2, 10))
    mask = torch.ones((2, 10)).bool()
    mask[:, -3:] = False

    # changing the padding should not change the output at the other positions

    x_other_padding = x.clone()
    x_other_padding[:, -3:] = (x_other_padding[:, -3:] + 1) % 256

    out = model(x, mask = mask)
    out_other_padding = model(x_other_padding, mask = mask)

    assert torch.allclose(out[:, :-3], out_other_padding[:, :-3], atol = 1e-5)

def test_prompts_given_as_list_tensor():
    from x_transformers import AutoregressiveWrapper

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 64,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    wrapped = AutoregressiveWrapper(model)

    seq = torch.randint(0, 128, (3, 32))

    loss = wrapped(seq)
    loss.backward()

    sampled = wrapped.generate([
        torch.randint(0, 128, (3,)),
        torch.randint(0, 128, (5,)),
        torch.randint(0, 128, (2,)),
        torch.randint(0, 128, (7,)),
    ], 16)

    assert sampled.shape == (4, 16)

def test_external_key_values():
    from x_transformers import AutoregressiveWrapper

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_dim_head = 16
        )
    )

    seq = torch.randint(0, 128, (3, 32))

    key_values = [
        (torch.randn(3, 2, 16, 16), torch.randn(3, 2, 16, 16)),
        (torch.randn(3, 2, 16, 16), torch.randn(3, 2, 16, 16)),
    ]

    additional_kv_mask = torch.randint(0, 2, (3, 16)).bool()

    logits = model(seq, self_attn_additional_kv = key_values, additional_kv_mask = additional_kv_mask)

def test_learned_head_attn_sink():

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_head_learned_sink = True
        )
    )

    seq = torch.randint(0, 128, (3, 32))

    logits = model(seq)

@param('add_gain', (False, True))
def test_input_dependent_learned_head_attn_sink(add_gain):

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 128,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_dim_head = 16,
            attn_head_learned_sink = True,
            attn_head_learned_sink_input_dependent = True,
            attn_head_learned_sink_add_gain = add_gain,
            attn_head_learned_sink_reference_mass = 0.2
        )
    )

    seq = torch.randint(0, 256, (2, 32))

    logits = model(seq)

    assert logits.shape == (2, 32, 256)

    logits.sum().backward()

def test_accept_layer_intermediates():
    from x_transformers import TransformerWrapper, Decoder, AutoregressiveWrapper

    vlm = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
        )
    )

    seq = torch.randint(0, 128, (3, 32))
    mask = torch.randint(0, 2, (3, 32)).bool()

    _, intermediates = vlm(seq, return_intermediates = True)

    action_model = Decoder(
        dim = 64,
        depth = 2,
        heads = 4,
    )

    seq = torch.randn(3, 16, 64)

    embeds = action_model(
        seq,
        self_attn_additional_kv = intermediates,
        detach_additional_kv = True,
        additional_kv_mask = mask
    )

    assert embeds.shape == (3, 16, 64)

@param('use_loss_weight', (False, True))
@param('schedule', ('linear', 'cosine'))
def test_simple_mdlm(
    use_loss_weight,
    schedule
):
    from x_transformers.nonautoregressive_wrapper import NonAutoregressiveWrapper

    model = TransformerWrapper(
        num_tokens = 128 + 1,
        max_seq_len = 32,
        attn_layers = Encoder(
            dim = 64,
            depth = 2,
            rotary_pos_emb = True
        )
    )

    nar = NonAutoregressiveWrapper(
        model,
        mask_id = 128,
        schedule = schedule,
        use_simple_mdlm_loss_weight = use_loss_weight
    )

    seq = torch.randint(0, 128, (2, 32))

    loss = nar(seq)
    assert torch.isfinite(loss.loss) and loss.loss.item() > 0
    loss.loss.backward()

def test_nar_custom_schedule():
    from x_transformers.nonautoregressive_wrapper import NonAutoregressiveWrapper

    model = TransformerWrapper(
        num_tokens = 16 + 1,
        max_seq_len = 32,
        attn_layers = Encoder(
            dim = 16,
            depth = 1,
            rotary_pos_emb = True
        )
    )

    nar = NonAutoregressiveWrapper(
        model,
        mask_id = 16,
        steps = 4,
        schedule = lambda t: 1. - t ** 2
    )

    seq = torch.randint(0, 16, (2, 32))

    loss = nar(seq)
    loss.loss.backward()

    sampled = nar.generate()
    assert sampled.shape == (32,)

    # retained token remasking and critic labels on unmasked positions

    base_logits = torch.tensor([[[5., 0., -10.], [3., 0., -10.], [2., 0., -10.], [1., 0., -10.]]])
    flip_logits = torch.tensor([[[0., 5., -10.], [3., 0., -10.], [2., 0., -10.], [1., 0., -10.]]])

    class StubNet(Module):
        emb_dim, num_tokens, max_seq_len, output_is_log_prob = 4, 3, 4, False
        def forward(self, seq, return_logits_and_embeddings = False, **kwargs):
            logits = flip_logits if (seq != 2).any() else base_logits
            return (logits, None) if return_logits_and_embeddings else logits

    stub = StubNet()

    for can_remask in (False, True):
        remask_nar = NonAutoregressiveWrapper(stub, mask_id = 2, steps = 4, can_mask_prev_unmasked = can_remask)
        assert remask_nar.generate(start_temperature = 0.).tolist() == [int(can_remask), 0, 0, 0]

    orig_seq = torch.ones((1, 4), dtype = torch.long)
    critic_nar = NonAutoregressiveWrapper(
        stub,
        mask_id = 2,
        schedule = lambda t: torch.full_like(t, 0.25),
        token_critic = lambda x: torch.where(x != orig_seq, 10., -10.)[..., None],
        use_simple_mdlm_loss_weight = False
    )

    assert critic_nar(orig_seq, only_train_critic = True, generator_sample_temperature = 1e-3).critic_loss < 1e-3

def test_qk_clip_attn():
    from x_transformers import Attention

    x = torch.randn(1, 1024, 512)

    attn = Attention(dim = 512, dim_out = 384)

    out, intermediates = attn(x, return_intermediates = True)

    attn.qk_clip_(intermediates, tau = 100)

def test_qk_clip_attn_layers():
    from x_transformers import TransformerWrapper, Decoder

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(dim = 512, depth = 2)
    )

    seq = torch.randint(0, 256, (1, 1024))

    out, intermediates = model(seq, return_intermediates = True)

    model.attn_qk_clip_(intermediates)

def test_vae():
    from x_transformers.gpt_vae import GPTVAE

    model = GPTVAE(
        num_tokens = 128,
        max_seq_len = 32,
        dim = 64,
        depth = 2,
        enc_depth = 2
    )

    seq = torch.randint(0, 128, (1, 32))

    loss = model(seq)
    loss.backward()

    style = torch.randint(0, 128, (1, 32))

    out = model.generate(seq[:, :16], 16, seq_for_latents = style)

def test_muon_params():
    from x_transformers import Attention, FeedForward, Encoder

    attn = Attention(dim = 512, dim_out = 384)
    assert len(list(attn.muon_parameters())) == 2

    ff = FeedForward(dim = 512)

    assert len(list(ff.muon_parameters())) == 2

    enc = Encoder(dim = 512, depth = 2)
    assert len(enc.muon_parameters()) > 0

def test_stochastic_attn():
    from x_transformers import Attention

    attn = Attention(dim = 512, gumbel_softmax = True)
    out, intermediate = attn(torch.randn(1, 1024, 512), return_intermediates = True)

    assert out.shape == (1, 1024, 512)

    from x_transformers.attend import log_prob_from_hard_attend
    log_probs = log_prob_from_hard_attend(intermediate)
    assert log_probs.shape == (1, 8, 1024)

@param('head_learned_sink', (True, False))
@param('attn_cog_signed', (True, 2, [0, 3], [True, False, True, False, False, False, False, False]))
def test_attn_negative_weights(
    head_learned_sink,
    attn_cog_signed
):
    from x_transformers import TransformerWrapper, Decoder

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 128,
            depth = 2,
            heads = 8,
            attn_cog_signed = attn_cog_signed,
            attn_head_learned_sink = head_learned_sink
        ),
    )

    x = torch.randint(0, 256, (1, 10))

    logits = model(x)
    logits.sum().backward()

def test_cog_signed_spec_validation():
    from x_transformers.attend.flash_utils import resolve_cog_signed_spec, has_cog_signed

    assert resolve_cog_signed_spec(False, heads = 4) == (False, None)
    assert resolve_cog_signed_spec(True, heads = 4) == (True, None)
    assert resolve_cog_signed_spec(0, heads = 4) == (False, None)
    assert resolve_cog_signed_spec(4, heads = 4) == (True, None)
    assert resolve_cog_signed_spec([], heads = 4) == (False, None)
    assert resolve_cog_signed_spec(set(), heads = 4) == (False, None)
    assert resolve_cog_signed_spec([False] * 4, heads = 4) == (False, None)
    assert resolve_cog_signed_spec([True] * 4, heads = 4) == (True, None)
    assert resolve_cog_signed_spec({0, 1, 2, 3}, heads = 4) == (True, None)
    assert resolve_cog_signed_spec(torch.zeros(4, dtype = torch.bool), heads = 4) == (False, None)
    assert resolve_cog_signed_spec(torch.ones(4, dtype = torch.bool), heads = 4) == (True, None)

    expected = torch.tensor([True, False, True, False])
    for spec in ([0, 2], {0, 2}, [True, False, True, False], expected):
        enabled, mask = resolve_cog_signed_spec(spec, heads = 4)
        assert enabled and torch.equal(mask, expected)

    enabled, mask = resolve_cog_signed_spec(2, heads = 4)
    assert enabled and torch.equal(mask, torch.tensor([True, True, False, False]))

    assert not has_cog_signed(False) and not has_cog_signed(0) and not has_cog_signed([False, False])
    assert has_cog_signed(2) and has_cog_signed([0, 2]) and has_cog_signed(expected)

    for bad in (-1, 5, [0, 0], [0, 4], [-1], [True, False], [0, True], 'bad', torch.tensor([1, 0])):
        with pytest.raises(AssertionError):
            resolve_cog_signed_spec(bad, heads = 4)

@param('per_token_latents', (False, True))
@param('dec_head_depth', (0, 4))
@param('separate_seq_for_latents', (False, True))
def test_free(
    dec_head_depth,
    per_token_latents,
    separate_seq_for_latents
):
    from x_transformers.free_transformer import FreeTransformer

    model = FreeTransformer(
        num_tokens = 256,
        max_seq_len = 1024,
        dim = 512,
        heads = 8,
        dec_head_depth = dec_head_depth,
        dec_tail_depth = 4,
        enc_depth = 2,
        kl_loss_weight = 1.,
        per_token_latents = per_token_latents,
        latent_bits = 8
    )

    seq = torch.randint(0, 256, (1, 1024))

    separate_seq_for_latents = torch.randint(0, 256, (1, 32)) if separate_seq_for_latents else None

    loss, (ar_loss, aux_loss) = model(seq, separate_seq_for_latents, return_all_losses = True)
    loss.backward()

    assert aux_loss.numel() == 1

    rand_indices = torch.randint(0, 2 ** 8, ())
    generated = model.generate(seq[:, :1], 32, latents = rand_indices)

    assert generated.shape == (1, 32)

def test_kv_input_residual():
    attn = Decoder(
        dim = 256,
        depth = 2,
        heads = 4,
        cross_attend = True
    )

    tokens = torch.randn(3, 32, 256)
    context = torch.randn(3, 64, 256)

    condition = torch.randn(2, 3, 64, 256)

    out = attn(tokens, context = context, cross_attn_kv_residuals = condition)

    assert tokens.shape == out.shape

@param('orthog_project', (False, True))
@param('orthog_project_per_head', (False, True))
@param('orthog_project_learned_gate', (False, True))
def test_belief_attn(
    orthog_project,
    orthog_project_per_head,
    orthog_project_learned_gate
):
    from x_transformers import TransformerWrapper, Decoder

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 512,
            depth = 6,
            heads = 8,
            attn_kv_heads = 4,
            rotary_pos_emb = True,
            attn_orthog_projected_values = orthog_project,
            attn_orthog_projected_values_per_head = orthog_project_per_head,
            attn_orthog_projected_values_learned_gate = orthog_project_learned_gate
        )
    )

    x = torch.randint(0, 256, (1, 10))

    logits = model(x)
    logits.sum().backward()

def test_derf():
    from x_transformers import TransformerWrapper, Decoder

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 512,
            depth = 6,
            heads = 8,
            attn_kv_heads = 4,
            rotary_pos_emb = True,
            use_derf = True
        )
    )

    x = torch.randint(0, 256, (1, 10))

    logits = model(x)

def test_pope():
    from x_transformers import TransformerWrapper, Decoder

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 512,
            depth = 6,
            heads = 8,
            polar_pos_emb = True,
        )
    )

    x = torch.randint(0, 256, (1, 10))

    logits = model(x)

@param('pos_emb_type', (None, 'rotary', 'polar'))
def test_seq_start_pos_parity(pos_emb_type):

    pos_emb_kwargs = {} if not exists(pos_emb_type) else {f'{pos_emb_type}_pos_emb': True}

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 512,
        input_not_include_cache = True,
        attn_layers = Decoder(
            dim = 32,
            depth = 2,
            heads = 4,
            attn_kv_heads = 2,
            attn_num_mem_kv = 2,
            polar_bias_uniform_init = True,
            **pos_emb_kwargs
        )
    )

    model.eval()

    seq_len = 10
    batch_size = 2
    seq_start_pos = torch.tensor([5, 0])

    x = torch.randint(0, 256, (batch_size, seq_len))

    # parallel

    parallel_logits = model(x, seq_start_pos = seq_start_pos)

    # unpadded parity

    unpadded_logits = model(x[:1, 5:])
    assert torch.allclose(unpadded_logits, parallel_logits[:1, 5:], atol = 1e-5)

    # sequential

    seq_logits = []
    cache = None

    for i in range(seq_len):
        logits, cache = model(
            x[:, i:i+1],
            cache = cache,
            seq_start_pos = seq_start_pos,
            return_intermediates = True
        )
        seq_logits.append(logits)

    seq_logits = torch.cat(seq_logits, dim = 1)

    is_not_masked = torch.arange(seq_len) >= seq_start_pos[:, None]

    assert torch.allclose(parallel_logits[is_not_masked], seq_logits[is_not_masked], atol = 1e-5)

@param('pos_emb_type', ('rotary', 'polar'))
@param('num_mem_kv', (0, 2))
@param('alibi_pos_bias', (False, True))
def test_pos_emb_parity(pos_emb_type, num_mem_kv, alibi_pos_bias):
    pos_emb_kwargs = {f'{pos_emb_type}_pos_emb': True}

    model = Decoder(
        dim = 128,
        depth = 2,
        heads = 4,
        attn_num_mem_kv = num_mem_kv,
        alibi_pos_bias = alibi_pos_bias,
        polar_bias_uniform_init = True,
        **pos_emb_kwargs
    )

    model.eval()

    # parallel

    seq = torch.randn(2, 15, 128)

    parallel_logits = model(seq)

    # prompt pass

    prompt = seq[:, :10]
    cache = None
    all_seq_logits = []

    logits, cache = model(prompt, cache = cache, return_hiddens = True)
    all_seq_logits.append(logits[:, -1:])

    assert torch.allclose(logits, parallel_logits[:, :10], atol = 1e-5)

    # mems parity

    if num_mem_kv == 0:
        rest_logits = model(seq[:, 10:], mems = cache.hiddens)
        assert torch.allclose(parallel_logits, torch.cat((logits, rest_logits), dim = 1), atol = 1e-5)

    # sequential

    for i in range(4):
        input_embeds = seq[:, 10 + i : 10 + i + 1]
        logits, cache = model(input_embeds, cache = cache, return_hiddens = True)
        all_seq_logits.append(logits[:, -1:])

    seq_logits = torch.cat(all_seq_logits, dim = 1)

    parallel_logits_without_prompt = parallel_logits[:, 9 : 14]

    assert torch.allclose(seq_logits, parallel_logits_without_prompt, atol = 1e-5)

def test_continuous_transformer_external_projects():
    from x_transformers.continuous import ContinuousTransformerWrapper

    dim = 32
    project_in = nn.Linear(16, dim, bias = False)
    project_out = nn.Linear(dim, 16, bias = False)

    model = ContinuousTransformerWrapper(
        project_in = project_in,
        project_out = project_out,
        attn_layers = AttentionLayers(
            dim = dim,
            depth = 1,
            heads = 4
        )
    )

    x = torch.randn(1, 16, 16)
    logits = model(x)

    assert logits.shape == (1, 16, 16)

def test_continuous_transformer_return_mems():
    from x_transformers.continuous import ContinuousTransformerWrapper

    torch.manual_seed(0)

    model = ContinuousTransformerWrapper(
        dim_in = 8,
        dim_out = 8,
        max_seq_len = 32,
        max_mem_len = 10,
        attn_layers = Decoder(
            dim = 16,
            depth = 2,
            heads = 2
        )
    )
    model.eval()

    x1 = torch.randn(2, 6, 8)
    x2 = torch.randn(2, 6, 8)

    out1, mems1 = model(x1, return_mems = True)
    assert out1.shape == (2, 6, 8)
    assert len(mems1) == 2
    assert all(m.shape == (2, 6, 16) and not m.requires_grad for m in mems1)

    out2, mems2 = model(x2, mems = mems1, return_mems = True)
    assert out2.shape == (2, 6, 8)
    assert all(m.shape == (2, 10, 16) and not m.requires_grad for m in mems2)
    assert not torch.allclose(out2, model(x2))

    out2_interm, interm2 = model(x2, mems = mems1, return_mems = True, return_intermediates = True)
    assert torch.allclose(out2_interm, out2, atol = 1e-6)
    assert interm2.mems is not None
    expected_mems2 = [torch.cat((m, h), dim = -2)[:, -10:] for m, h in zip(mems1, interm2.hiddens)]
    for got, expected, interm_mem in zip(mems2, expected_mems2, interm2.mems):
        assert torch.allclose(got, expected, atol = 1e-6)
        assert torch.allclose(interm_mem, expected, atol = 1e-6)
        assert not interm_mem.requires_grad

    model_no_mem = ContinuousTransformerWrapper(
        dim_in = 8,
        dim_out = 8,
        max_seq_len = 32,
        max_mem_len = 0,
        attn_layers = Decoder(
            dim = 16,
            depth = 2,
            heads = 2
        )
    )
    _, empty_mems1 = model_no_mem(x1, return_mems = True)
    _, empty_mems2 = model_no_mem(x2, mems = empty_mems1, return_mems = True)
    assert all(m.shape == (2, 0, 16) for m in empty_mems2)

@param('qkv_receive_diff_residuals', (False, True))
def test_attn_aggregated_residuals(
    qkv_receive_diff_residuals
):
    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 512,
            depth = 4,
            heads = 8,
            attn_aggregated_residuals = True,
            qkv_receive_diff_residuals = qkv_receive_diff_residuals
        )
    )

    x = torch.randint(0, 256, (2, 128))

    logits = model(x)
    logits.sum().backward()

@param('num_views', (1, 3))
@param('heads', (1, 4))
def test_attn_aggregated_residual_query_conditioned_on_latest_hidden(
    num_views,
    heads
):
    from x_transformers.x_transformers import AttentionResidual

    res = AttentionResidual(dim = 32, num_views = num_views, heads = heads, lora_rank = 4)

    assert isinstance(res.to_keys, nn.RMSNorm)

    hiddens = [torch.randn(2, 5, 32) for _ in range(3)]

    out = res(hiddens)
    out_changed = res([*hiddens[:-1], torch.randn(2, 5, 32)])

    expected_shape = (
        *((num_views,) if num_views > 1 else ()),
        *((heads,) if heads > 1 else ()),
        2, 5, 32
    )

    assert out.shape == expected_shape
    assert not torch.allclose(out, out_changed)

@param('group_dim', (None, 0))
def test_grouped_linear(group_dim):
    from x_transformers.x_transformers import GroupedLinear

    layer = GroupedLinear(32 * 4, 64, groups = 4, bias = True, group_dim = group_dim)
    x = torch.randn(4, 2, 5, 32) if group_dim == 0 else torch.randn(2, 5, 32 * 4)
    out = layer(x)

    assert out.shape == (2, 5, 64)
    assert layer.weight.numel() == 64 * 32

    # group isolation: perturbing group 0 only changes output slice 0

    x_pert = x.clone()
    if group_dim == 0:
        x_pert[0] += 1.
    else:
        x_pert[..., :32] += 1.

    out_pert = layer(x_pert)

    assert not torch.allclose(out[..., :16], out_pert[..., :16])
    assert torch.allclose(out[..., 16:], out_pert[..., 16:])

@param('qkv_receive_diff_residuals', (False, True))
@param('attn_res_heads', (2, 4))
def test_multihead_attn_aggregated_residuals(
    qkv_receive_diff_residuals,
    attn_res_heads
):
    from x_transformers.x_transformers import GroupedLinear

    torch.manual_seed(0)

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 64,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 8,
            attn_dim_head = 8,
            attn_aggregated_residuals = True,
            attn_aggregated_residual_kwargs = dict(lora_rank = 8),
            attn_res_heads = attn_res_heads,
            qkv_receive_diff_residuals = qkv_receive_diff_residuals,
            attn_gate_values = True,
            attn_gate_values_headwise = True,
            attn_gate_value_heads = True,
            rotary_pos_emb = True,
            verbose = False
        )
    )

    assert any(isinstance(m, GroupedLinear) for m in model.modules())

    # feedforward stays single-head while attention layers use attn_res_heads

    attn_integrators = [li for lt, li in zip(model.attn_layers.layer_types, model.attn_layers.layer_integrators) if lt == 'a']
    ff_integrators = [li for lt, li in zip(model.attn_layers.layer_types, model.attn_layers.layer_integrators) if lt == 'f']
    assert all(li.heads == attn_res_heads for li in attn_integrators)
    assert all(li.heads == 1 for li in ff_integrators)

    optim = torch.optim.AdamW(model.parameters(), lr = 1e-2)
    tokens = torch.randint(0, 128, (2, 10))

    logits = model(tokens)
    logits.sum().backward()

    for integrator in model.attn_layers.layer_integrators:
        assert integrator.to_query[1].up.weight.grad is not None

    last_attn_integrator = attn_integrators[-1]
    assert last_attn_integrator.to_query[1].up.weight.grad.abs().sum() > 0

    optim.step()
    model.eval()

    # residual heads specialize after a gradient step

    with torch.no_grad():
        sample_hiddens = [torch.randn(2, 4, 64) for _ in range(3)]
        head_mixes = last_attn_integrator(sample_hiddens)
        mix = head_mixes[0] if qkv_receive_diff_residuals else head_mixes
        assert not torch.allclose(mix[0], mix[1])

    # full vs kv-cached decoding parity

    with torch.no_grad():
        full_logits = model(tokens)
        first_logits, cache = model(tokens[:, :4], return_intermediates = True)
        all_logits = [first_logits]

        for i in range(4, 10):
            next_logits, cache = model(tokens[:, :(i + 1)], cache = cache, return_intermediates = True)
            all_logits.append(next_logits)

    assert full_logits.shape == (2, 10, 128)
    assert torch.allclose(full_logits, torch.cat(all_logits, dim = 1), atol = 1e-5)

def test_multihead_attn_aggregated_residuals_gqa_and_cross_attn():
    # GQA (kv_heads < res_heads) + shared attn_aggregated_residual_heads + cross-attention

    model = Decoder(
        dim = 64,
        depth = 2,
        heads = 8,
        attn_dim_head = 8,
        attn_kv_heads = 2,
        cross_attend = True,
        attn_aggregated_residuals = True,
        attn_aggregated_residual_heads = 4,
        attn_aggregated_residual_kwargs = dict(lora_rank = 8)
    )

    x = torch.randn(2, 8, 64)
    context = torch.randn(2, 6, 64)

    out = model(x, context = context)
    assert out.shape == (2, 8, 64)
    out.sum().backward()

    # qk_clip_ works in-place with GroupedLinear + GQA

    with torch.no_grad():
        _, intermediates = model(x, context = context, return_hiddens = True)
        q_weight_before = model.layers[0][1].to_q.weight.clone()
        model.attn_qk_clip_(intermediates, tau = 1e-2)
        assert not torch.allclose(model.layers[0][1].to_q.weight, q_weight_before)

    # MQA (one_kv_head) + low-rank value gate with multi-head attention residuals

    mqa_model = Decoder(
        dim = 64,
        depth = 2,
        heads = 8,
        attn_dim_head = 8,
        attn_one_kv_head = True,
        attn_gate_values = True,
        attn_gate_values_rank = 16,
        attn_aggregated_residuals = True,
        attn_aggregated_residual_heads = 4,
        attn_aggregated_residual_kwargs = dict(lora_rank = 8)
    )

    out = mqa_model(x)
    assert out.shape == (2, 8, 64)
    out.sum().backward()

    # direct Attention(..., res_heads > 1) called with context works out of the box

    direct_cross_attn = Attention(dim = 64, heads = 8, dim_head = 8, res_heads = 4)
    assert direct_cross_attn(torch.randn(4, 2, 8, 64), context = context).shape == (2, 8, 64)

    # guards: invalid res_heads / kv_res_heads / integrate_layers combinations

    with pytest.raises(AssertionError):
        Attention(dim = 64, heads = 8, res_heads = 1, kv_res_heads = 2)

    with pytest.raises(AssertionError):
        Decoder(dim = 64, depth = 2, heads = 8, attn_aggregated_residual_heads = 4)

    with pytest.raises(AssertionError):
        Decoder(dim = 64, depth = 2, heads = 8, attn_res_heads = 4)

    with pytest.raises(AssertionError):
        Decoder(dim = 64, depth = 2, heads = 8, integrate_layers = True, attn_aggregated_residuals = True, attn_aggregated_residual_heads = 4, attn_aggregated_residual_kwargs = dict(lora_rank = 8))

def test_causal_override():
    model = TransformerWrapper(
        num_tokens = 20000,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 128,
            depth = 2,
            heads = 8
        )
    )

    x = torch.randint(0, 20000, (2, 1024))

    logits = model(x, causal = False)
    assert logits.shape == (2, 1024, 20000)

def test_repeat_blocks_multiple():
    from x_transformers import Decoder

    decoder = Decoder(
        dim = 64,
        depth = 6,
        heads = 4
    )

    x = torch.randn(1, 10, 64)

    repeat_blocks = ((2, 2), (5, 2))
    out, intermediates = decoder(x, repeat_blocks = repeat_blocks, return_hiddens = True)

    # original depth 6. layer 2 repeated twice (+1), layer 5 repeated twice (+1). total blocks = 8.
    # layer hiddens: 1 (input) + 8 * 2 (attn, ff) = 17
    repeat_num_layers = len(intermediates.layer_hiddens)
    assert repeat_num_layers == 17

def test_looped():
    from x_transformers import Decoder, AutoregressiveWrapper

    decoder = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 32,
        looped = True,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            pre_and_post_norm = True
        )
    )

    tokens = torch.randint(1, 256, (1, 10))

    ar_wrapper = AutoregressiveWrapper(
        decoder,
        looped_loss_threshold_exit = 0.05
    )

    loss = ar_wrapper(tokens)
    loss.backward()

    logits, intermediates = decoder(tokens, return_intermediates = True)

    assert len(intermediates.exit_logits) == 4
    assert len(intermediates.all_pred_logits) == 4

    token = tokens[:, :1]

    maybe_early_exit_logit, intermediates = decoder(token, max_looped_steps = 5, looped_inference = True, return_intermediates = True)
    assert maybe_early_exit_logit.shape == (1, 1, 256)
    assert intermediates.exit_indices < 5

    five_recurrence_logit, intermediates = decoder(token, looped_steps = 5, looped_inference = True, return_intermediates = True)
    assert five_recurrence_logit.shape == (1, 1, 256)
    assert intermediates.exit_indices == 4

    # generate with fixed number of loops, say for extrapolation

    sampled, intermediates = ar_wrapper.generate(token, seq_len = 8, max_looped_steps = 5, return_intermediates = True)
    assert (intermediates.exit_indices < 5).all()

    sampled, intermediates = ar_wrapper.generate(token, seq_len = 8, looped_steps = 5, return_intermediates = True)
    assert (intermediates.exit_indices == 4).all()

    # with special prompt kv cache handling as in the paper (at each recurrent step, the generated token sees the kv cache of the prompt for that step)

    sampled, intermediates = ar_wrapper.generate(tokens, seq_len = 16, max_looped_steps = 5, return_intermediates = True)

    assert exists(intermediates.looped_prompt_kv_cache)
    assert (intermediates.exit_indices < 5).all()

def test_orthog_residual():
    from x_transformers import TransformerWrapper, Decoder

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 512,
            depth = 2,
            heads = 8,
            orthog_residual = True
        )
    )

    x = torch.randint(0, 256, (1, 10))

    logits = model(x)
    assert logits.shape == (1, 10, 256)

    loss = logits.sum()
    loss.backward()

@param('learned', (False, True))
def test_mv_split_residual(learned):
    from x_transformers import TransformerWrapper, Decoder

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 512,
            depth = 2,
            heads = 8,
            mv_split_residual = True,
            pre_and_post_norm = True,
            residual_fn_kwargs = dict(learned = learned)
        )
    )

    x = torch.randint(0, 256, (2, 10))
    mask = torch.randint(0, 2, (2, 10)).bool()

    logits = model(x, mask = mask)
    assert logits.shape == (2, 10, 256)

    loss = logits.sum()
    loss.backward()

@param('learned', (False, True))
def test_mv_split_residual_causal(learned):
    from x_transformers import TransformerWrapper, Decoder, AutoregressiveWrapper

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            mv_split_residual = True,
            pre_and_post_norm = True,
            residual_fn_kwargs = dict(learned = learned)
        )
    ).eval()

    x = torch.randint(0, 256, (2, 10))
    mask = torch.ones((2, 10)).bool()
    mask[0, :3] = False

    x_changed = x.clone()
    x_changed[:, -1] = (x[:, -1] + 1) % 256

    with torch.no_grad():
        logits = model(x, mask = mask)
        logits_changed = model(x_changed, mask = mask)

    # changing the last token must not affect any earlier position

    assert torch.allclose(logits[:, :-1], logits_changed[:, :-1], atol = 1e-6)

    # kv cache is disabled for the causal prefix mean, so cached and uncached decoding should agree

    wrapper = AutoregressiveWrapper(model)
    prompt = torch.randint(0, 256, (2, 4))

    cached = wrapper.generate(prompt, 8, cache_kv = True, temperature = 0.)
    uncached = wrapper.generate(prompt, 8, cache_kv = False, temperature = 0.)

    assert torch.equal(cached, uncached)

def test_softclamp_ff():
    from x_transformers import TransformerWrapper, Decoder

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 512,
            depth = 2,
            heads = 8,
            ff_glu = True,
            ff_swish = True,
            ff_glu_softclamp = True,
            ff_glu_gate_softclamp_value = 10.,
            ff_glu_up_softclamp_value = 10.
        )
    )

    x = torch.randint(0, 256, (1, 10))

    logits = model(x)
    assert logits.shape == (1, 10, 256)

    loss = logits.sum()
    loss.backward()

def test_softclamp_ff_assert():
    from x_transformers import FeedForward

    with pytest.raises(AssertionError):
        FeedForward(16, glu = True, relu_squared = True, glu_softclamp = True)

@param('loss_type', ('l1', 'l2'))
@param('has_lens', (False, True))
@param('bottleneck_type', ('deterministic', 'variational'))
def test_continuous_autoencoder(
    loss_type,
    has_lens,
    bottleneck_type
):
    from x_transformers.continuous_autoencoder import ContinuousTransformerAutoencoder

    model = ContinuousTransformerAutoencoder(
        dim = 512,
        enc_depth = 2,
        dec_depth = 2,
        max_seq_len = 64,
        dim_latent = 256,
        bottleneck_type = bottleneck_type,
        loss_type = loss_type,
        deterministic_bottleneck_kwargs = dict(activation = nn.Tanh())
    )

    x = torch.randn(2, 64, 512)
    lens = torch.tensor([64, 32]) if has_lens else None

    loss, (recon_loss, aux_loss) = model(x, lens = lens, return_all_losses = True)
    loss.backward()

    assert recon_loss.ndim == 0

    unreduced_loss, (unreduced_recon_loss, _) = model(x, lens = lens, return_all_losses = True, return_unreduced_loss = True)
    assert unreduced_loss.shape == (2,)
    assert unreduced_recon_loss.shape == (2,)

    # getting latents

    latents = model.encode(x, lens = lens)

    assert latents.shape == (2, 256)

@param('attn_sigmoid', (False, True))
def test_inverted_cross_attn(attn_sigmoid):
    from x_transformers import CrossAttender

    cross_attender = CrossAttender(
        dim = 512,
        cross_attn_dim_context = 256,
        depth = 3,
        heads = 8,
        cross_attn_inverted_attention = (True, False, True),
        cross_attn_sigmoid = attn_sigmoid
    )

    queries = torch.randn(2, 64, 512)
    context = torch.randn(2, 128, 256)

    # random masks
    mask = torch.ones(2, 64).bool()
    mask[:, 60:] = False

    context_mask = torch.ones(2, 128).bool()
    context_mask[:, 120:] = False

    out = cross_attender(queries, context = context, mask = mask, context_mask = context_mask)

    assert out.shape == (2, 64, 512)

def test_custom_cross_attn_masks():
    from x_transformers import CrossAttender

    torch.manual_seed(0)

    model = CrossAttender(
        dim = 16,
        custom_layers = ('c', 'c'),
        heads = 2,
        cross_attn_dim_context = 12,
        pre_norm_has_final_norm = False
    )

    queries = torch.randn(2, 5, 16)
    context = torch.randn(2, 4, 12)

    row_mask = torch.ones(2, 5, dtype = torch.bool)
    row_mask[:, 3:] = False

    context_mask = torch.ones(2, 4, dtype = torch.bool)
    context_mask[:, 2:] = False

    attn_mask = torch.ones(5, 4, dtype = torch.bool)
    attn_mask[:, 2:] = False

    def cross_attn_outputs(**kwargs):
        outputs = []

        def store_output(_, __, out):
            outputs.append(out[0] if isinstance(out, tuple) else out)

        handlers = [layer[1].register_forward_hook(store_output) for layer in model.layers if isinstance(layer[1], Attention)]

        try:
            model(queries, context = context, **kwargs)
        finally:
            for handler in handlers:
                handler.remove()

        return outputs

    # row mask -> only masked queries update, per layer

    out = model(queries, context = context, cross_attn_mask = row_mask)
    assert torch.equal(out[~row_mask], queries[~row_mask])

    first, second = cross_attn_outputs(cross_attn_mask = (row_mask, None))
    assert torch.equal(first[~row_mask], torch.zeros_like(first[~row_mask]))
    assert not torch.allclose(second[~row_mask], torch.zeros_like(second[~row_mask]))

    # key padding mask -> zeroes layer output when all keys masked, per layer

    first, second = cross_attn_outputs(context_mask = (None, torch.zeros_like(context_mask)))
    assert not torch.allclose(first, torch.zeros_like(first))
    assert torch.equal(second, torch.zeros_like(second))

    # arbitrary attn mask -> 2d / 4d, per layer

    out_attn_mask = model(queries, context = context, cross_attn_attn_mask = attn_mask)
    out_context_mask = model(queries, context = context, context_mask = context_mask)
    assert torch.allclose(out_attn_mask, out_context_mask)

    head_mask = attn_mask[None, None].expand(2, 2, -1, -1)
    assert torch.allclose(out_attn_mask, model(queries, context = context, cross_attn_attn_mask = head_mask))

    first, second = cross_attn_outputs(cross_attn_attn_mask = (None, torch.zeros_like(attn_mask)))
    assert not torch.allclose(first, torch.zeros_like(first))
    assert torch.equal(second, torch.zeros_like(second))

    # single tensor broadcasts to all cross attn layers

    out_global = model(queries, context = context, context_mask = context_mask)
    assert torch.allclose(out_global, model(queries, context = context, context_mask = (context_mask, context_mask)))

def test_cross_attn_masks_two_per_block():
    torch.manual_seed(1)

    num_blocks = 2
    model = Decoder(
        dim = 16,
        heads = 2,
        cross_attend = True,
        cross_attn_dim_context = 12,
        custom_layers = ('a', 'c', 'c', 'f') * num_blocks
    )

    x = torch.randn(2, 6, 16)

    even_context = torch.randn(2, 4, 12)
    odd_context = torch.randn(2, 7, 12)

    even_context_mask = torch.ones(2, 4, dtype = torch.bool)
    even_context_mask[:, 2:] = False

    odd_context_mask = torch.ones(2, 7, dtype = torch.bool)
    odd_context_mask[:, 5:] = False

    contexts = (even_context, odd_context) * num_blocks
    context_masks = (even_context_mask, odd_context_mask) * num_blocks

    even = torch.ones(2, 6, dtype = torch.bool)
    even[:, 1::2] = False

    odd = ~even

    outputs = []

    def store_output(_, __, out):
        outputs.append(out[0] if isinstance(out, tuple) else out)

    cross_layers = [layer[1] for layer_type, layer in zip(model.layer_types, model.layers) if layer_type == 'c']
    handles = [block.register_forward_hook(store_output) for block in cross_layers]

    try:
        model(x, context = contexts, context_mask = context_masks, cross_attn_mask = (even, odd) * num_blocks)
    finally:
        for handle in handles:
            handle.remove()

    # each block -> even cross attn updates even tokens from even context, odd cross attn updates odd tokens from odd context

    for even_layer, odd_layer in zip(outputs[::2], outputs[1::2]):
        assert not torch.allclose(even_layer[even], torch.zeros_like(even_layer[even]))
        assert torch.equal(even_layer[~even], torch.zeros_like(even_layer[~even]))

        assert not torch.allclose(odd_layer[~even], torch.zeros_like(odd_layer[~even]))
        assert torch.equal(odd_layer[even], torch.zeros_like(odd_layer[even]))

def test_cross_attn_routes_context_per_layer():
    from x_transformers import CrossAttender

    torch.manual_seed(2)

    model = CrossAttender(
        dim = 16,
        custom_layers = ('c', 'c'),
        heads = 2,
        cross_attn_dim_context = 12,
        pre_norm_has_final_norm = False
    )

    model.eval()

    queries = torch.randn(2, 5, 16)
    context_a = torch.randn(2, 4, 12)
    context_b = torch.randn(2, 7, 12)

    def cross_outputs(contexts):
        outputs = []

        def store_output(_, __, out):
            outputs.append(out[0] if isinstance(out, tuple) else out)

        handles = [layer[1].register_forward_hook(store_output) for layer in model.layers if isinstance(layer[1], Attention)]

        try:
            model(queries, context = contexts)
        finally:
            for handle in handles:
                handle.remove()

        return outputs

    base = cross_outputs((context_a, context_b))
    changed_b = cross_outputs((context_a, context_b + 1.))

    # first cross attn only sees context a, second only context b

    assert torch.allclose(base[0], changed_b[0])
    assert not torch.allclose(base[1], changed_b[1])

    changed_a = cross_outputs((context_a + 1., context_b))
    assert not torch.allclose(base[0], changed_a[0])

def test_cross_attn_mask_with_layer_dropout():
    from x_transformers import CrossAttender

    torch.manual_seed(0)

    model = CrossAttender(
        dim = 16,
        custom_layers = ('c', 'c'),
        heads = 2,
        cross_attn_dim_context = 12,
        pre_norm_has_final_norm = False,
        layer_dropout = (1., 0.)
    )

    model.train()

    queries = torch.randn(2, 5, 16)
    context = torch.randn(2, 4, 12)

    row_mask = torch.ones(2, 5, dtype = torch.bool)
    row_mask[:, 3:] = False

    # first cross attn layer is dropped -> second must still receive its own mask

    out = model(queries, context = context, cross_attn_mask = (None, row_mask))
    assert torch.equal(out[~row_mask], queries[~row_mask])

def test_cross_attn_mask_with_cache():
    from x_transformers import Decoder

    torch.manual_seed(0)

    model = Decoder(
        dim = 16,
        heads = 2,
        cross_attend = True,
        cross_attn_dim_context = 12,
        custom_layers = ('c',),
        pre_norm_has_final_norm = False
    )

    x = torch.randn(2, 5, 16)
    context = torch.randn(2, 4, 12)

    _, cache = model(x, context = context, return_hiddens = True)

    next_x = torch.randn(2, 1, 16)
    row_mask = torch.zeros(2, 1, dtype = torch.bool)

    out = model(next_x, context = context, cache = cache, cross_attn_mask = row_mask)
    assert torch.equal(out, next_x)

@param('use_custom_loss', ('none', 'kl', 'next_latent'))
@param('ttt_use_muon', (False, True))
@param('episodic_mem_len', (0, 16))
def test_ttt_equivalency(use_custom_loss, ttt_use_muon, episodic_mem_len):
    seed = 42

    from copy import deepcopy
    from x_transformers.xl_autoregressive_wrapper import XLAutoregressiveWrapper, TTTModuleWrapper, TTTMetaLearningTargetKLLoss

    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 64,
        max_mem_len = 64,
        attn_layers = Decoder(
            dim = 128,
            depth = 2,
            heads = 4
        )
    )

    model_clone = deepcopy(model)

    wrapper_base = with_seed(seed)(XLAutoregressiveWrapper)(
        model,
        tbptt_steps = 1000,
        episodic_mem_len = episodic_mem_len
    )

    custom_loss = None
    ttt_next_latent_loss = use_custom_loss == 'next_latent'

    if use_custom_loss == 'kl':
        custom_loss = TTTMetaLearningTargetKLLoss(dim = 128, num_classes = 128)

    ttt_module_paths = ('attn_layers.layers.0.1.to_v',)
    if episodic_mem_len > 0:
        ttt_module_paths += ('episodic_mems',)

    wrapper_ttt = with_seed(seed)(XLAutoregressiveWrapper)(
        model_clone,
        tbptt_steps = 1000,
        episodic_mem_len = episodic_mem_len,
        ttt_module_paths = ttt_module_paths,
        ttt_lr = 0.,
        ttt_use_muon = ttt_use_muon,
        ttt_muon_lr = 0.,
        ttt_custom_loss_module = custom_loss,
        ttt_next_latent_loss = ttt_next_latent_loss
    )

    # longer sequence to trigger inner ttt gradient updates

    x = torch.randint(0, 128, (2, 129))

    loss_base = wrapper_base(x)
    loss_ttt = wrapper_ttt(x)

    # the next latent loss goes through the vmap'd functional_call path, which has slight numerical differences
    atol = 1e-3 if ttt_next_latent_loss else 1e-5

    assert torch.allclose(loss_base, loss_ttt, atol = atol)

    loss_base.backward()
    loss_ttt.backward()

    params_base = dict(model.named_parameters())
    params_ttt = dict(model_clone.named_parameters())

    for name_base, p_base in params_base.items():
        assert exists(p_base.grad)

        if name_base not in params_ttt:
            continue

        p_ttt = params_ttt[name_base]

        assert exists(p_ttt.grad)
        assert torch.allclose(p_base.grad, p_ttt.grad, atol = 1e-3 if ttt_next_latent_loss else 1e-4)

    if exists(custom_loss):
        for p in custom_loss.parameters():
            assert exists(p.grad)

    if ttt_next_latent_loss:
        for p in wrapper_ttt.ttt_custom_loss_module.parameters():
            assert exists(p.grad)

    # test generate equivalency

    prompt = x[:, :100]

    out_base = with_seed(seed)(wrapper_base.generate)(prompt, 10, temperature = 0.)
    out_ttt = with_seed(seed)(wrapper_ttt.generate)(prompt, 10, temperature = 0.)

    # custom loss introduces slight numerical differences that can flip argmax on untrained nets
    # assert torch.all(out_base == out_ttt)

    # test that ttt > 0 actually changes the output

    wrapper_ttt_actual = with_seed(seed)(XLAutoregressiveWrapper)(
        deepcopy(model),
        tbptt_steps = 1000,
        episodic_mem_len = episodic_mem_len,
        ttt_module_paths = ttt_module_paths,
        ttt_lr = 1.0,
        ttt_use_muon = ttt_use_muon,
        ttt_muon_lr = 1.0,
        ttt_custom_loss_module = deepcopy(custom_loss) if exists(custom_loss) else None,
        ttt_next_latent_loss = ttt_next_latent_loss
    )

    out_ttt_actual = with_seed(seed)(wrapper_ttt_actual.generate)(prompt, 10, temperature = 0.)

    assert not torch.all(out_base == out_ttt_actual)

    # test reset_all

    TTTModuleWrapper.reset_all(wrapper_ttt_actual)

    for wrapper in wrapper_ttt_actual.ttt_wrappers.values():
        assert not exists(wrapper.batch_params)

@param('episodic_mem_len', (0, 16))
def test_ttt_low_rank(episodic_mem_len):
    from x_transformers.xl_autoregressive_wrapper import XLAutoregressiveWrapper, LowRankLinear

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 512,
        max_mem_len = 512,
        attn_layers = Decoder(
            dim = 256,
            depth = 2,
            heads = 4
        )
    )

    to_v_path = 'attn_layers.layers.0.1.to_v'
    low_rank_dim = 32

    wrapper_ttt = XLAutoregressiveWrapper(
        model,
        tbptt_steps = 1000,
        episodic_mem_len = episodic_mem_len,
        ttt_module_paths = (to_v_path,),
        ttt_low_rank_paths = ((to_v_path, low_rank_dim),),
        ttt_lr = 1e-2
    )

    net_prefix = 'net.' if episodic_mem_len > 0 else ''
    wrapped_path = f'{net_prefix}{to_v_path}'

    # the weight is replaced with two low rank matrices, which hold the ttt memories

    to_v_wrapper = wrapper_ttt.ttt_wrappers[wrapped_path]

    assert isinstance(to_v_wrapper.module, LowRankLinear)
    assert to_v_wrapper.module.weight_a.shape == (256, low_rank_dim)
    assert to_v_wrapper.module.weight_b.shape == (low_rank_dim, 256)

    # the low rank matrices are both the source and target of the ttt update

    assert (wrapped_path, wrapped_path) in wrapper_ttt.ttt_paths_map

    x = torch.randint(0, 256, (2, 1025))

    loss = wrapper_ttt(x)

    assert exists(loss)

    # the ttt memories are stored in the low rank matrices, no full weight

    batch_params = to_v_wrapper.batch_params

    assert 'weight' not in batch_params
    assert batch_params['weight_a'].shape == (2, 256, low_rank_dim)
    assert batch_params['weight_b'].shape == (2, low_rank_dim, 256)

    # gradients flow into the low rank matrices

    loss.backward()

    for name in ('weight_a', 'weight_b'):
        assert exists(getattr(to_v_wrapper.module, name).grad)

    # the memories are stored in the low rank matrices at test time, the memory being the product of the two matrices

    def memory(params):
        return params['weight_a'][0] @ params['weight_b'][0]

    # the memory starts out zero

    wrapper_ttt.init_ttt(2)

    batch_params = to_v_wrapper.batch_params

    assert torch.allclose(memory(batch_params), torch.zeros_like(memory(batch_params)))

    params_before = {name: p.clone() for name, p in batch_params.items()}

    wrapper_ttt(torch.randint(0, 256, (2, 1025)))

    batch_params = to_v_wrapper.batch_params

    assert not torch.allclose(memory(batch_params), memory(params_before))
    assert not torch.allclose(batch_params['weight_b'], params_before['weight_b'])

def test_ttt_source_target_mapping():
    import copy
    from einops import repeat
    from x_transformers.xl_autoregressive_wrapper import XLAutoregressiveWrapper
    from x_transformers import Decoder, TransformerWrapper

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 32,
        max_mem_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    # feedforward from layer 2 (index 3) to layer 1 (index 1)

    src_w1_path, tgt_w1_path = 'attn_layers.layers.3.1.ff.0.0', 'attn_layers.layers.1.1.ff.0.0'
    src_w2_path, tgt_w2_path = 'attn_layers.layers.3.1.ff.2', 'attn_layers.layers.1.1.ff.2'

    wrapper = XLAutoregressiveWrapper(
        model,
        tbptt_steps = 16,
        ttt_module_paths = (
            (src_w1_path, tgt_w1_path),
            (src_w2_path, tgt_w2_path),
        ),
        ttt_lr = 1.0,
        ttt_use_muon = False,
    )

    x = torch.randint(0, 256, (2, 65))

    loss = wrapper(x)
    loss.backward()

    src_w1_wrapper = wrapper.ttt_wrappers[src_w1_path]
    tgt_w1_wrapper = wrapper.ttt_wrappers[tgt_w1_path]

    # target batch_params should be updated

    target_weight = tgt_w1_wrapper.batch_params['weight']
    tgt_base_weight = repeat(tgt_w1_wrapper.module.weight, '... -> b ...', b = x.shape[0])
    assert not torch.allclose(target_weight, tgt_base_weight)

    # source batch_params should not be updated

    source_weight = src_w1_wrapper.batch_params['weight']
    src_base_weight = repeat(src_w1_wrapper.module.weight, '... -> b ...', b = x.shape[0])
    assert torch.allclose(source_weight, src_base_weight)

def test_ttt_custom_loss_optimization():
    from x_transformers.xl_autoregressive_wrapper import XLAutoregressiveWrapper, TTTMetaLearningTargetKLLoss
    from x_transformers import Encoder, TransformerWrapper

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 32,
        max_mem_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    custom_loss = TTTMetaLearningTargetKLLoss(dim = 64, num_classes = 256)

    wrapper_ttt = XLAutoregressiveWrapper(
        model,
        tbptt_steps = 100,
        ttt_module_paths = ('attn_layers.layers.0.1.to_v',),
        ttt_lr = 1e-3,
        ttt_custom_loss_module = custom_loss
    )

    opt = torch.optim.Adam(list(model.parameters()) + list(custom_loss.parameters()), lr=1e-3)

    x = torch.randint(0, 256, (2, 65))

    loss1 = wrapper_ttt(x)
    loss1.backward()
    opt.step()
    opt.zero_grad()

    loss2 = wrapper_ttt(x)
    loss2.backward()

    # Make sure parameters of the custom loss are receiving gradients and being updated
    assert any(exists(p.grad) for p in custom_loss.parameters())
    assert loss2 < loss1

    opt.step()
    opt.zero_grad()

    # Generate test
    prompt = x[:, :10]
    out = wrapper_ttt.generate(prompt, 5, temperature = 0.)
    assert out.shape == (2, 5)

def test_ttt_sleep_phase():
    from x_transformers.xl_autoregressive_wrapper import XLAutoregressiveWrapper
    from x_transformers import Decoder, TransformerWrapper

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 32,
        max_mem_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    wrapper_ttt = XLAutoregressiveWrapper(
        model,
        tbptt_steps = 100,
        ttt_module_paths = ('attn_layers.layers.0.1.to_v',),
        ttt_lr = 1e-3
    )

    x = torch.randint(0, 256, (2, 65))

    # Test dropout_mems and ttt_recurrent_steps
    loss = wrapper_ttt(x, dropout_mems = True, ttt_recurrent_steps = 2)
    loss.backward()

    assert loss.ndim == 0

@param('batch_size', (2, 4))
def test_ttt_write_batch_size_independent(batch_size):
    # the ttt inner loop loss is reduced per batch element (dim = -1), so the memory
    # write must be identical whether a sequence is processed alone or in a batch

    from x_transformers.xl_autoregressive_wrapper import XLAutoregressiveWrapper
    from x_transformers import Decoder, TransformerWrapper

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 32,
        max_mem_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    wrapper_ttt = XLAutoregressiveWrapper(
        model,
        tbptt_steps = 32,
        ttt_module_paths = ('episodic_mems',),
        episodic_mem_len = 8,
        ttt_lr = 10.
    )

    def write_memory(seq):
        wrapper_ttt.init_ttt(seq.shape[0])

        logits, intermediates = wrapper_ttt.net(seq[:, :-1], return_intermediates = True)

        wrapper_ttt.update_ttt(logits, seq[:, 1:], create_graph = False, intermediates = intermediates)

        return wrapper_ttt.ttt_wrappers['episodic_mems'].batch_params['mem_kv'].detach()

    seqs = torch.randint(0, 256, (batch_size, 33))

    mem_batched = write_memory(seqs)
    mem_single = torch.stack([write_memory(seqs[i:i + 1])[0] for i in range(batch_size)])

    assert torch.allclose(mem_batched, mem_single, atol = 1e-4)

@param('ttt_decay_to_init', (False, True))
@param('ttt_use_muon', (False, True))
def test_ttt_adaptive_e2e(ttt_decay_to_init, ttt_use_muon):
    from x_transformers.xl_autoregressive_wrapper import XLAutoregressiveWrapper, TTTModuleWrapper
    from x_transformers import Decoder, TransformerWrapper

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 32,
        max_mem_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    wrapper = XLAutoregressiveWrapper(
        model,
        tbptt_steps = 2,
        ttt_module_paths = ('attn_layers.layers.3.1.ff.0.0', 'attn_layers.layers.3.1.ff.2'),
        ttt_lr = 1e-1,
        ttt_wd = 0.05,
        ttt_decay_to_init = ttt_decay_to_init,
        ttt_learn_lr_wd = True,
        ttt_data_gated_lr_wd = True,
        ttt_grad_clip = 1.0,
        ttt_use_muon = ttt_use_muon,
        ttt_muon_lr = 1e-1
    )

    x = torch.randint(0, 256, (2, 97))
    loss = wrapper(x)
    loss.backward()

    assert exists(wrapper.ttt_learned_log_lr_wd.grad)
    assert exists(wrapper.ttt_gate.proj.weight.grad)

    out = wrapper.generate(x[:, :40], 10, temperature = 0.9, eos_token = 1)
    assert out.shape == (2, 10)

    TTTModuleWrapper.reset_all(wrapper)
    for mod in wrapper.ttt_wrappers.values():
        assert not exists(mod.batch_params)
        assert not exists(mod.init_batch_params)

@param('dynamics_type', ('residual', 'gru', 'custom'))
@param('loss_type', ('smooth_l1', 'mse_and_cosine_sim'))
def test_next_latent(dynamics_type, loss_type):
    from x_transformers.next_latent_wrapper import NextLatentWrapper

    transformer = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 384,
            depth = 2,
            heads = 6,
        )
    )

    if dynamics_type == 'custom':
        from x_transformers.next_latent_wrapper import ResidualDynamics
        custom_mlp = nn.Sequential(
            nn.Linear(384 * 2, 384),
            nn.GELU(),
            nn.Linear(384, 384)
        )
        dynamics_network = ResidualDynamics(custom_mlp)

    elif dynamics_type == 'residual':
        dynamics_network = nn.Sequential(
            nn.Linear(384 * 2, 384),
            nn.GELU(),
            nn.Linear(384, 384)
        )

    else:
        dynamics_network = None

    model = NextLatentWrapper(
        transformer,
        dim = 384,
        loss_type = loss_type,
        dynamics_type = dynamics_type,
        dynamics_network = dynamics_network,
        num_rollouts = 2,
        next_latent_loss_weight = 1.0,
        kl_loss_weight = 1.0
    )

    x = torch.randint(0, 256, (2, 128))
    loss, loss_breakdown = model(x, return_loss_breakdown = True)

    assert loss.ndim == 0
    loss.backward()

def test_layer_schedule():
    from x_transformers import layer_schedule

    x = torch.randn(1, 10, 256)

    # 1. tapered feedforward multiplier
    # smoothly decreasing cosine schedule for the expansion factor from 6 to 2 over 12 layers

    ff_mult_schedule = layer_schedule(start = 6, end = 2, depth = 12, schedule = 'cosine')
    assert len(ff_mult_schedule) == 12

    decoder = Decoder(
        dim = 256,
        depth = 12,
        heads = 8,
        ff_mult = ff_mult_schedule
    )

    assert decoder(x).shape == (1, 10, 256)

    # 2. varying attention dropout across depth
    # increase attention dropout from 0.0 at first layer to 0.5 at last layer

    attn_dropout_schedule = layer_schedule(start = 0.0, end = 0.5, depth = 12, schedule = 'linear')

    decoder = Decoder(
        dim = 256,
        depth = 12,
        heads = 8,
        attn_dropout = attn_dropout_schedule
    )

    assert decoder(x).shape == (1, 10, 256)

    # 3. progressive feedforward dropout with custom schedules
    # custom exponential dropout increasing across depth

    custom_dropout = lambda start, end, t: start + (end - start) * (t ** 2)
    ff_dropout_schedule = layer_schedule(start = 0.0, end = 0.5, depth = 12, schedule = custom_dropout)

    decoder = Decoder(
        dim = 256,
        depth = 12,
        heads = 8,
        ff_dropout = ff_dropout_schedule
    )

    assert decoder(x).shape == (1, 10, 256)

    # 4. fine-grained manual specification
    # bypass layer_schedule helper by passing a tuple of length depth

    manual_ff_mult = (4, 4, 4, 8, 8, 8, 2, 2, 2, 1, 1, 1)

    decoder = Decoder(
        dim = 256,
        depth = 12,
        heads = 8,
        ff_mult = manual_ff_mult
    )

    assert decoder(x).shape == (1, 10, 256)

def test_relative_proj_positional_bias():
    from x_transformers import TransformerWrapper, Encoder
    from x_transformers.x_transformers import RelativeProjPositionalBias

    rel_proj_bias = RelativeProjPositionalBias(dim = 256, heads = 4, num_distance_basis = 16, max_dist = 64)
    x = torch.randn(2, 10, 256)
    bias = rel_proj_bias(x)
    assert bias.shape == (2, 4, 10, 10)

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Encoder(
            dim = 256,
            depth = 2,
            heads = 4,
            attn_use_rel_proj_pos_bias = True
        )
    )
    tokens = torch.randint(0, 256, (2, 10))
    out = model(tokens)
    assert out.shape == (2, 10, 256)
    out.sum().backward()

@param('use_latent_kv', (False, True))
@param('num_mem_kv', (0, 2))
@param('alibi_pos_bias', (False, True))
@param('use_external_kv', (False, True))
def test_relative_proj_positional_bias_combinations(
    use_latent_kv,
    num_mem_kv,
    alibi_pos_bias,
    use_external_kv
):
    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_dim_head = 16,
            alibi_pos_bias = alibi_pos_bias,
            attn_num_mem_kv = num_mem_kv,
            attn_use_rel_proj_pos_bias = True,
            attn_use_latent_q = True,
            attn_dim_latent_q = 32,
            attn_use_latent_kv = use_latent_kv,
            attn_dim_latent_kv = 32
        )
    ).eval()

    tokens = torch.randint(0, 256, (2, 10))
    additional_kv = [(torch.randn(2, 4, 3, 16), torch.randn(2, 4, 3, 16))] * 2 if use_external_kv else None

    with torch.no_grad():
        logits, intermediates = model(tokens, self_attn_additional_kv = additional_kv, return_intermediates = True)

        first_logits, cache = model(tokens[:, :4], self_attn_additional_kv = additional_kv, return_intermediates = True)
        all_logits = [first_logits]

        for i in range(4, 10):
            next_logits, cache = model(tokens[:, :(i + 1)], cache = cache, self_attn_additional_kv = additional_kv, return_intermediates = True)
            all_logits.append(next_logits)

    assert logits.shape == (2, 10, 256)
    assert torch.allclose(logits, torch.cat(all_logits, dim = 1), atol = 1e-5)

    num_prefix_kv = num_mem_kv + (3 if use_external_kv else 0)
    if num_prefix_kv > 0:
        for inter in intermediates.attn_intermediates:
            assert torch.allclose(inter.pre_softmax_attn[..., :num_prefix_kv], inter.qk_similarities[..., :num_prefix_kv])

def test_prefix_kv_with_data_dependent_alibi_and_max_attend_past():
    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_dim_head = 16,
            attn_num_mem_kv = 2,
            attn_max_attend_past = 4,
            attn_data_dependent_alibi = True,
            attn_use_rel_proj_pos_bias = True
        )
    ).eval()

    tokens = torch.randint(0, 256, (2, 10))
    additional_kv = [(torch.randn(2, 4, 3, 16), torch.randn(2, 4, 3, 16))] * 2

    with torch.no_grad():
        logits, intermediates = model(tokens, self_attn_additional_kv = additional_kv, return_intermediates = True)

    assert logits.shape == (2, 10, 256)

    for inter in intermediates.attn_intermediates:
        assert torch.allclose(inter.pre_softmax_attn[..., :5], inter.qk_similarities[..., :5])

@param('repulsive_loss_weight', (0., 0.1))
@param('antithetic_noise', (False, True))
def test_xm_latent_decoder(
    repulsive_loss_weight,
    antithetic_noise
):
    from x_transformers.xm_latent_decoder import XMLatentDecoder

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 512,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    decoder = XMLatentDecoder(
        net = model,
        num_latents = 4,
        candidates = 2,
        always_latent_proj = True,
        repulsive_loss_weight = repulsive_loss_weight,
        antithetic_noise = antithetic_noise
    )

    assert isinstance(decoder.latent_proj, torch.nn.Linear)

    x = torch.randint(0, 256, (2, 32))

    # test forward loss calculation

    loss = decoder(x)
    assert loss.ndim == 0
    assert not torch.isnan(loss)

    # test loss with different candidates

    loss_k1 = decoder(x, candidates = 1)
    loss_k4 = decoder(x, candidates = 4)
    assert loss_k1.ndim == 0 and loss_k4.ndim == 0

    # test custom latents

    custom_latents = torch.randn(2, 2, 4, 64)
    loss_latents = decoder(x, latents = custom_latents)
    assert loss_latents.ndim == 0
    assert not torch.isnan(loss_latents)

    # test latent_drop_prob

    loss_dropped = decoder(x, latent_drop_prob = 1.0)
    assert loss_dropped.ndim == 0
    assert not torch.isnan(loss_dropped)

    # test unconditioned generate

    start_tokens = x[:, :4]
    gen = decoder.generate(start_tokens, seq_len = 8)
    assert gen.shape == (2, 8)

    # test conditioned generate with custom latents

    latents_input = torch.randn(2, 4, 64)
    gen_cond = decoder.generate(start_tokens, seq_len = 8, latents = latents_input)
    assert gen_cond.shape == (2, 8)

    # test candidate latents generate

    def max_confidence(logits):
        top2 = logits.softmax(dim = -1).topk(2, dim = -1).values
        return (top2[..., 0] - top2[..., 1]).mean(dim = -1).argmax(dim = -1)

    gen_candidates = decoder.generate_with_candidate_latents(start_tokens, seq_len = 8, candidates = 3, winner_fn = max_confidence)
    assert gen_candidates.shape == (2, 8)

    # test returning best latents

    gen_cand, (all_latents, winner_indices) = decoder.generate_with_candidate_latents(start_tokens, seq_len = 8, candidates = 3, winner_fn = max_confidence, return_best_latents = True)
    assert gen_cand.shape == (2, 8)
    assert all_latents.shape == (2, 3, 4, 64)
    assert winner_indices.shape == (2,)

    # test sequence mask & variable lengths

    x_padded = torch.randint(0, 256, (2, 32))
    mask = torch.ones((2, 32), dtype = torch.bool)
    mask[0, 20:] = False
    mask[1, 25:] = False

    loss_masked = decoder(x_padded, mask = mask, candidates = 3)
    assert loss_masked.ndim == 0 and not torch.isnan(loss_masked)

    # test custom winner_fn (ex. highest entropy)

    def highest_entropy_winner(losses, intermediates):
        logits = intermediates.logits
        probs = logits.softmax(dim = -1)
        log_probs = logits.log_softmax(dim = -1)
        return - (probs * log_probs).sum(dim = -1).mean(dim = -1)

    loss = decoder(x, winner_fn = highest_entropy_winner)
    assert not torch.isnan(loss)
    loss.backward()

def test_xm_factorized_latent_decoder():
    from x_transformers.xm_latent_decoder import XMLatentDecoder, lowest_loss_winner_fn

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 512,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    def highest_entropy(losses, intermediates):
        logits = intermediates.logits
        probs = logits.softmax(dim = -1)
        log_probs = logits.log_softmax(dim = -1)
        return - (probs * log_probs).sum(dim = -1).mean(dim = -1)

    winner_fns = (
        lowest_loss_winner_fn,
        highest_entropy
    )

    decoder = XMLatentDecoder(
        net = model,
        num_latents = 2,
        candidates = 3,
        winner_fns = winner_fns
    )

    x = torch.randint(0, 256, (2, 32))

    # verify that when exploring one latent, other latents are held constant across candidates
    # while the transformer is conditioned on both latents

    _, cand_latents_0 = decoder(x, active_latent_index = 0, return_loss = False)
    assert cand_latents_0.shape == (2, 3, 2, 64)
    assert torch.allclose(cand_latents_0[:, 0, 1], cand_latents_0[:, 1, 1])
    assert not torch.allclose(cand_latents_0[:, 0, 0], cand_latents_0[:, 1, 0])
    assert torch.allclose(cand_latents_0[:, :, 0].mean(dim = 1), torch.zeros(2, 64), atol = 1e-5)

    _, cand_latents_1 = decoder(x, active_latent_index = 1, return_loss = False)
    assert cand_latents_1.shape == (2, 3, 2, 64)
    assert torch.allclose(cand_latents_1[:, 0, 0], cand_latents_1[:, 1, 0])
    assert not torch.allclose(cand_latents_1[:, 0, 1], cand_latents_1[:, 1, 1])

    # forward loss (stochastically selects one latent to explore while holding others constant)

    loss = decoder(x)
    assert not torch.isnan(loss)
    loss.backward()

    # researcher can also explicitly specify which latent to explore

    loss_latent_1 = decoder(x, active_latent_index = 1)
    assert not torch.isnan(loss_latent_1)

    # factorized generation with candidate latents

    start_tokens = x[:, :4]

    def max_confidence(logits):
        top2 = logits.softmax(dim = -1).topk(2, dim = -1).values
        return (top2[..., 0] - top2[..., 1]).mean(dim = -1).argmax(dim = -1)

    gen = decoder.generate_with_candidate_latents(
        start_tokens,
        seq_len = 8,
        winner_fn = max_confidence
    )

    assert gen.shape == (2, 8)

def test_xm_flexible_slot_latents():
    from x_transformers.xm_latent_decoder import XMLatentDecoder

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 512,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4
        )
    )

    decoder = XMLatentDecoder(
        net = model,
        num_latents = 4,
        candidates = 3
    )

    x = torch.randint(0, 256, (2, 32))
    start_tokens = x[:, :4]

    z0, z1, z2, z3 = (torch.randn(2, 64) for _ in range(4))

    # a specific latent can be passed for one of the slots, multiple, or all, with None for random

    _, cand_latents = decoder(x, latents = (z0, None, None, None), active_latent_index = 1, return_loss = False)
    assert cand_latents.shape == (2, 3, 4, 64)
    assert torch.allclose(cand_latents[:, 0, 0], z0)

    _, cand_latents = decoder(x, latents = (z0, None, z2, None), active_latent_index = 1, return_loss = False)
    assert torch.allclose(cand_latents[:, 0, 0], z0)
    assert torch.allclose(cand_latents[:, 0, 2], z2)

    _, cand_latents = decoder(x, latents = (z0, z1, z2, z3), active_latent_index = 0, return_loss = False)
    assert torch.allclose(cand_latents[:, 0, 1], z1)
    assert torch.allclose(cand_latents[:, 0, 2], z2)
    assert torch.allclose(cand_latents[:, 0, 3], z3)

    # one latent per slot must be given

    with pytest.raises(AssertionError):
        decoder(x, latents = (z0, z1))

    # forward loss, generation, and candidate generation accept the same

    loss = decoder(x, latents = (z0, None, z2, None), active_latent_index = 1)
    assert not torch.isnan(loss)
    loss.backward()

    gen = decoder.generate(start_tokens, seq_len = 8, latents = (z0, None, None, None))
    assert gen.shape == (2, 8)

    def max_confidence(logits):
        top2 = logits.softmax(dim = -1).topk(2, dim = -1).values
        return (top2[..., 0] - top2[..., 1]).mean(dim = -1).argmax(dim = -1)

    gen = decoder.generate_with_candidate_latents(start_tokens, seq_len = 8, winner_fn = max_confidence, latents = (None, None, z2, None), active_latent_index = 1)
    assert gen.shape == (2, 8)

@param('x_config', ((False, None), (False, 8), (True, None)))
@param('h_config', ((False, None), (False, 8), (True, None)))
@param('swiglu_values', (False, True))
def test_attn_gating(x_config, h_config, swiglu_values):
    x_headwise, x_rank = x_config
    h_headwise, h_rank = h_config

    attn = Attention(
        dim = 128,
        heads = 4,
        dim_head = 32,
        causal = True,
        gate_values = True,
        gate_values_headwise = x_headwise,
        gate_values_rank = x_rank,
        output_gate = True,
        output_gate_headwise = h_headwise,
        output_gate_rank = h_rank,
        swiglu_values = swiglu_values
    )

    x = torch.randn(2, 32, 128)
    out = attn(x)

    out.sum().backward()

def test_recirculation():
    from x_transformers import AutoregressiveWrapper
    from x_transformers.recirculation import Recirculation

    net = TransformerWrapper(
        num_tokens = 64,
        max_seq_len = 64,
        attn_layers = Decoder(
            dim = 8,
            depth = 4,
            heads = 4,
            rotary_pos_emb = True
        )
    )

    model = Recirculation(
        net,
        source_layer = 3,
        destination_layer = 1,
        alpha = 0.15
    )

    x = torch.randint(0, 64, (2, 8))

    logits = model(x)
    assert logits.shape == (2, 8, 64)

    logits.sum().backward()

    # works within the autoregressive wrapper

    wrapper = AutoregressiveWrapper(model)

    generated = wrapper.generate(torch.randint(0, 64, (2, 4)), 16)
    assert generated.shape == (2, 16)

    # generate a bit past the max sequence length, with cache truncation

    generated = wrapper.generate(torch.randint(0, 64, (2, 60)), 16)
    assert generated.shape == (2, 16)

    # multiple source / destination routes, each with its own alpha

    multi = Recirculation(
        net,
        source_layer = (2, 3),
        destination_layer = (0, 1),
        alpha = (0.1, 0.2)
    )

    logits = multi(x)
    assert logits.shape == (2, 8, 64)

    logits.sum().backward()

    # learned mlp for the mixture coefficients

    learned = Recirculation(
        net,
        source_layer = 3,
        destination_layer = 1,
        use_learned = True
    )

    logits = learned(x)
    assert logits.shape == (2, 8, 64)

    logits.sum().backward()

    # learned mixer variant too

    learned_wrapper = AutoregressiveWrapper(learned)

    generated = learned_wrapper.generate(torch.randint(0, 64, (2, 4)), 16)
    assert generated.shape == (2, 16)

def test_only_attn():
    model = TransformerWrapper(
        num_tokens = 20000,
        max_seq_len = 1024,
        attn_layers = Decoder(
            dim = 512,
            depth = 12,
            heads = 8,
            only_attn = True,
            attn_qk_norm = True,
        )
    )

    assert model.attn_layers.num_ff_layers == 0

    x = torch.randint(0, 20000, (1, 1024))
    logits = model(x)
    logits.sum().backward()

def test_discover():
    from x_transformers.x_transformers import TransformerWrapper, Decoder
    from x_transformers.discover_wrapper import (
        DiscoverDecoder,
        TPREncoder,
        role_ids_for_tokens
    )

    # reversal task, 6 symbols over length 3

    model = DiscoverDecoder(
        decoder = TransformerWrapper(
            num_tokens = 8,
            max_seq_len = 16,
            attn_layers = Decoder(dim = 32, depth = 2, heads = 2, ff_mult = 2)
        ),
        num_fillers = 6,
        bos_id = 6,
        pad_id = 7,
        max_seq_len = 3
    )

    src = torch.randint(0, 6, (8, 3))
    tgt = src.flip(-1)

    # train on list reversal

    logits = model(src, tgt)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 8), tgt.reshape(-1))
    loss.backward()

    # decode from E

    encodings = model.encode(src)
    outputs = model.decode(encodings, torch.full((8,), 3))
    assert outputs.shape == (8, 3)

    # fit TPR to encodings, use in place of E

    tokens = torch.randint(0, 6, (256, 3))
    lengths = torch.full((256,), 3)
    mask = torch.ones(256, 3, dtype = torch.bool)
    role_ids = role_ids_for_tokens(tokens, lengths, 'bidirectional', max_seq_len = 3, num_fillers = 6)

    tpr = TPREncoder(dim = model.dim, num_fillers = 6, num_roles = 6)
    tpr.fit(tokens, role_ids, model.encode(tokens), mask = mask, steps = 40, batch_size = 64)

    approx_encodings = tpr(tokens, role_ids, mask)
    assert approx_encodings.shape == (256, model.dim)

    outputs = model.decode(approx_encodings, lengths)
    assert outputs.shape == (256, 3)

    # constituent surgery: swap a filler, decode edited encoding

    row = tokens[:1]
    edited = row.clone()
    edited[0, 1] = (int(row[0, 1]) + 1) % 6

    role_ids_old = role_ids_for_tokens(row, lengths[:1], 'bidirectional', max_seq_len = 3, num_fillers = 6)
    role_ids_new = role_ids_for_tokens(edited, lengths[:1], 'bidirectional', max_seq_len = 3, num_fillers = 6)

    outputs = model.surgery(row, edited, role_ids_old, role_ids_new, tpr)
    assert outputs.shape == (1, 3)

    # nonlinear MLP readout variant

    tpr_mlp = TPREncoder(dim = model.dim, num_fillers = 6, num_roles = 6, mlp_dim = 16)
    tpr_mlp.fit(tokens, role_ids, model.encode(tokens), mask = mask, steps = 20, batch_size = 128)

    approx_encodings = tpr_mlp(tokens, role_ids, mask)
    outputs = model.surgery(row, edited, role_ids_old, role_ids_new, tpr_mlp)
    assert approx_encodings.shape == (256, model.dim)
    assert outputs.shape == (1, 3)

@param('depth_scale_residual', (False, True, 0.5))
def test_depth_scale_residual(depth_scale_residual):
    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64,
            depth = 4,
            heads = 4,
            depth_scale_residual = depth_scale_residual
        )
    )

    x = torch.randint(0, 128, (2, 32))
    logits = model(x)
    logits.sum().backward()

@param('transition', ('glu', 'recycler'))
def test_full_bandwidth(transition):
    from x_transformers.full_bandwidth import FullBandwidth, LossBreakdown

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 1024,
        tie_embedding = True,
        post_emb_norm = True,
        attn_layers = Decoder(
            dim = 128,
            depth = 2,
            heads = 4,
            depth_scale_residual = True
        )
    )

    fb = FullBandwidth(model, temporal_parallel_passes = 2, transition = transition)

    tokens = torch.randint(0, 256, (2, 16))

    loss, all_logits = fb(tokens, temporal_parallel_passes = 3, return_all_pass_logits = True)
    assert loss.item() > 0
    assert len(all_logits) == 3

    loss_single = fb(tokens, temporal_parallel_passes = 1)
    assert loss_single.item() > 0

    logits = fb(tokens, temporal_parallel_passes = 3, return_loss = False)
    assert logits.shape == (2, 16, 256)

    loss, loss_breakdown = fb(tokens, temporal_parallel_passes = 3, return_loss_breakdown = True)
    assert exists(loss_breakdown.first_pass_loss)
    assert len(loss_breakdown.feedback_pass_losses) == 2
    assert len(loss_breakdown.all_pass_losses) == 3

    loss.backward()
    assert exists(model.token_emb.emb.weight.grad)

    # dynamic rollout loss weight

    loss_dynamic = fb(tokens, temporal_parallel_passes = 3, dynamic_rollout_loss_weight = True)
    assert loss_dynamic.item() > 0
    loss_dynamic.backward()

    # generate
 
    prompts = torch.randint(0, 256, (2, 5))

    sampled = fb.generate(prompts, seq_len = 10)
    assert sampled.shape == (2, 10)

    # 1d prompt

    sampled_1d = fb.generate(prompts[0], seq_len = 10)
    assert sampled_1d.shape == (10,)

    # generate with selective latent fusion

    sampled_selective = fb.generate(
        prompts,
        seq_len = 10,
        should_fuse_latent = lambda step: step < 5
    )
    assert sampled_selective.shape == (2, 10)

def test_full_bandwidth_recirculation():
    from x_transformers.full_bandwidth import FullBandwidth

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 512,
        tie_embedding = True,
        post_emb_norm = True,
        attn_layers = Decoder(
            dim = 64,
            depth = 4,
            heads = 4,
            attn_dim_head = 16,
            depth_scale_residual = True
        )
    )

    tokens = torch.randint(0, 256, (2, 16))

    patterns = (
        'prev',
        'self',
        'top_and_prev',
        ((4, 1), (4, 4), (3, 3), (2, 2)),
        ((4, 3, 'glu'), (3, 2, 'residual'), (2, 1, 'gru'))
    )

    for pattern in patterns:
        fb = FullBandwidth(
            model,
            temporal_parallel_passes = 2,
            recirc_pairs = pattern
        )

        loss = fb(tokens)
        assert loss.item() > 0
        loss.backward()

    prompts = torch.randint(0, 256, (2, 8))
    sampled = fb.generate(prompts, seq_len = 16)
    assert sampled.shape == (2, 16)

def test_full_bandwidth_ignore_index():
    from x_transformers.full_bandwidth import FullBandwidth

    torch.manual_seed(0)

    model = TransformerWrapper(
        num_tokens = 32,
        max_seq_len = 16,
        tie_embedding = True,
        post_emb_norm = True,
        attn_layers = Decoder(
            dim = 32,
            depth = 2,
            heads = 4,
            depth_scale_residual = True
        )
    )

    fb = FullBandwidth(model, temporal_parallel_passes = 2, transition = 'recycler')

    tokens = torch.randint(0, 32, (2, 8))
    padded = tokens.clone()
    padded[:, -2:] = -100

    loss = fb(padded)
    assert torch.isfinite(loss)
    loss.backward()

    # right-padding must not change the loss on the kept targets
    unpadded_loss = fb(tokens[:, :-2])
    assert torch.allclose(loss, unpadded_loss, atol = 1e-5)

def test_variable_width_schedule():
    from x_transformers import variable_width_schedule

    widths = variable_width_schedule(
        dim = 512,
        depth = 16,
        bottleneck_layer_ratio = 0.75,
        bottleneck_width_ratio = 0.3,
        round_to = 64
    )

    assert len(widths) == 16
    assert widths[0] == widths[-1]
    assert widths[11] == min(widths)
    assert all(w % 64 == 0 for w in widths)
    assert widths[0] > 512 > widths[11]

    # parameter matched to a constant-width baseline, up to rounding

    assert sum(w ** 2 for w in widths) == pytest.approx(16 * 512 ** 2, rel = 0.1)

def test_variable_width():
    torch.manual_seed(0)

    def create_model(variable_width):
        return TransformerWrapper(
            num_tokens = 256,
            max_seq_len = 128,
            attn_layers = Decoder(
                dim = 64,
                depth = 4,
                heads = 4,
                attn_dim_head = 16,
                variable_width = variable_width
            )
        )

    tokens = torch.randint(0, 256, (2, 32))

    # explicit per-block widths

    model = create_model((64, 32, 32, 64))

    assert model.attn_layers.layer_dims == (64, 64, 32, 32, 32, 32, 64, 64)
    assert model.attn_layers.residual_dim == 64

    logits = model(tokens)
    assert logits.shape == (2, 32, 256)
    logits.sum().backward()

    # paper x-shaped schedule, wide early and late layers with a narrow middle

    model = create_model(True)

    layer_dims = model.attn_layers.layer_dims

    assert model.attn_layers.residual_dim > 64
    assert layer_dims[0] == layer_dims[-1]
    assert min(layer_dims) < 64 < max(layer_dims)

    logits = model(tokens)
    assert logits.shape == (2, 32, 256)

    # kv cache parity

    model.eval()

    prompt = torch.randint(0, 256, (2, 16))
    logits, cache = model(prompt, return_intermediates = True)

    assert all(h.shape[-1] == model.attn_layers.residual_dim for h in cache.layer_hiddens)

    next_tokens = logits[:, -1:].argmax(dim = -1)
    extended = torch.cat((prompt, next_tokens), dim = -1)

    cached_logits = model(extended, cache = cache)
    full_logits = model(extended)

    assert torch.allclose(cached_logits[:, -1], full_logits[:, -1], atol = 1e-5)

def test_xval_full_length_padding_mask():
    from x_transformers import XValTransformerWrapper, XValAutoregressiveWrapper

    torch.manual_seed(0)

    model = XValTransformerWrapper(
        num_tokens = 4,
        numerical_token_id = 3,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 16,
            depth = 1,
            heads = 2
        )
    )

    wrapper = XValAutoregressiveWrapper(model).eval()

    ids = torch.randint(0, 4, (1, 10))
    nums = torch.randn(1, 10)

    # right padded key padding mask, same length as the sequence

    mask = torch.ones((1, 10), dtype = torch.bool)
    mask[:, 6:] = False

    loss = wrapper(ids, nums, mask = mask)

    # should equal the loss on the unpadded sequence

    unpadded_loss = wrapper(ids[:, :6], nums[:, :6])

    assert torch.allclose(loss, unpadded_loss, atol = 1e-6)

@param('cond_type', ('dsconv', 'ema'))
@param('every', (1, 2, 4, (0, 2)))
@param('ff_glu', (False, True))
def test_sequence_conditioner(cond_type, every, ff_glu):
    from torch_einops_utils.shape import shape, size
    from x_transformers import AutoregressiveWrapper, DSConvConditioner, EMAConditioner

    torch.manual_seed(0)

    cond = DSConvConditioner(32, dim_cond = 16, kernel_size = 4) if cond_type == 'dsconv' else EMAConditioner(32, dim_cond = 16)

    net = TransformerWrapper(
        num_tokens = 64,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 32,
            depth = 4,
            heads = 4,
            attn_dim_head = 8,
            rotary_pos_emb = True,
            ff_glu = ff_glu,
            seq_cond = cond,
            seq_cond_every = every,
            verbose = False
        )
    )

    model = AutoregressiveWrapper(net)
    optim = torch.optim.AdamW(model.parameters(), lr = 1e-2)

    seq = torch.randint(0, 64, (2, 10))
    model(seq).backward()
    optim.step()
    model.eval()

    # parallel forward vs short-prefill (len 2 < window 3) + step-by-step cached playback

    full_logits = net(seq)
    prefill, cache = net(seq[:, :2], return_intermediates = True)

    expected_mem_shape = (2, 16, 3) if cond_type == 'dsconv' else (2, 16)
    assert all(shape(mem, 'b d ...') == expected_mem_shape for mem in cache.seq_cond_caches)

    steps = [prefill]
    for t in range(2, size(seq, 'b [n]')):
        step_logit, cache = net(seq[:, :t + 1], cache = cache, return_intermediates = True)
        steps.append(step_logit)

    assert torch.allclose(full_logits, torch.cat(steps, dim = 1), atol = 1e-5)

    # e2e cached vs uncached generation and beam search parity

    prompt = seq[:, :3]
    assert torch.equal(
        model.generate(prompt, seq_len = 5, temperature = 0., cache_kv = True),
        model.generate(prompt, seq_len = 5, temperature = 0., cache_kv = False)
    )
    assert torch.equal(
        model.beam_search(prompt, seq_len = 4, beams = 2, cache_kv = True),
        model.beam_search(prompt, seq_len = 4, beams = 2, cache_kv = False)
    )

def test_split_and_custom_sequence_conditioner():
    from torch.nn import Module, GRU
    from einops import rearrange
    from torch_einops_utils.shape import shape, size
    from x_transformers import AutoregressiveWrapper, DSConvConditioner, EMAConditioner

    class CustomGRU(Module):
        def __init__(self, dim, dim_cond):
            super().__init__()
            self.gru = GRU(dim, dim_cond, batch_first = True)

        def forward(self, x, mem = None):
            mem = rearrange(mem, 'b d -> 1 b d') if exists(mem) else None
            cond, next_mem = self.gru(x, mem)
            return cond, rearrange(next_mem, '1 b d -> b d')

    torch.manual_seed(0)

    net = TransformerWrapper(
        num_tokens = 64,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 32,
            depth = 4,
            heads = 4,
            attn_dim_head = 8,
            rotary_pos_emb = True,
            ff_glu = True,
            attn_seq_cond = EMAConditioner(32, dt_min = 1e-4),
            ff_seq_cond = CustomGRU(32, 12),
            seq_cond_scale_groups = (2, 4),
            verbose = False
        )
    )

    model = AutoregressiveWrapper(net)
    optim = torch.optim.AdamW(model.parameters(), lr = 1e-2)

    seq = torch.randint(0, 64, (2, 8))
    model(seq).backward()
    optim.step()
    model.eval()

    full_logits = net(seq)
    prefill, cache = net(seq[:, :2], return_intermediates = True)
    steps = [prefill]

    for t in range(2, size(seq, 'b [n]')):
        step_logit, cache = net(seq[:, :t + 1], cache = cache, return_intermediates = True)
        steps.append(step_logit)

    assert torch.allclose(full_logits, torch.cat(steps, dim = 1), atol = 1e-5)
    assert torch.equal(
        model.beam_search(seq[:, :3], seq_len = 3, beams = 2, cache_kv = True),
        model.beam_search(seq[:, :3], seq_len = 3, beams = 2, cache_kv = False)
    )

    # cross-attention skipping, bfloat16 weights, and Decoder-only guard

    cross_dec = Decoder(dim = 32, depth = 2, heads = 4, attn_dim_head = 8, cross_attend = True, seq_cond = (EMAConditioner(32), DSConvConditioner(32))).bfloat16()
    assert shape(cross_dec(torch.randn(2, 6, 32, dtype = torch.bfloat16), context = torch.randn(2, 5, 32, dtype = torch.bfloat16)), 'b n d') == (2, 6, 32)

    with pytest.raises(AssertionError):
        Encoder(dim = 32, depth = 2, heads = 4, seq_cond = DSConvConditioner(32))

@param('block_size', (None, 1, 8))
@param('tie_embedding', (False, True))
@param('norm_pred_embed', (False, True))
@param('xm_candidates', (1, 2))
def test_flung(block_size, tie_embedding, norm_pred_embed, xm_candidates):
    from torch_einops_utils import exclusive_cumsum, lens_to_mask, pad_right_at_dim
    from x_transformers.flung import Flung, XMWrapper, semi_ar_mask, block_causal_mask
    from x_transformers.autoregressive_wrapper import top_k

    flung = Flung(
        num_tokens = 256,
        block_size = block_size,
        tie_embedding = tie_embedding,
        norm_pred_embed = norm_pred_embed,
        attn_layers = Encoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_dim_head = 64,
            attn_kv_heads = 2,
            rotary_pos_emb = True,
            use_adaptive_rmsnorm = True,
            use_adaptive_layerscale = True,
            dim_condition = 256,
            attn_flash = True
        )
    )

    model = XMWrapper(flung, candidates = xm_candidates)

    tokens = torch.randint(0, 256, (2, 24))
    loss = model(tokens)
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.allclose(flung.embed_table.norm(dim = -1), torch.full((256,), flung.embed_scale), atol = 1e-5)

    logits = torch.randn(2, 8, 256)
    pred_norms = flung.expected_embed(logits).norm(dim = -1)
    target_norms = torch.full_like(pred_norms, flung.embed_scale)

    assert torch.allclose(pred_norms, target_norms, atol = 1e-5) if norm_pred_embed else (pred_norms < flung.embed_scale).all()
    assert torch.allclose(flung.expected_embed(logits, norm_pred_embed = True).norm(dim = -1), target_norms, atol = 1e-5)
    assert (flung.expected_embed(logits, norm_pred_embed = False).norm(dim = -1) < flung.embed_scale).all()

    lens = torch.tensor([11, 20])
    mask = lens_to_mask(lens, 24)
    padded_tokens = tokens.masked_fill(~mask, -100)

    for kwargs in (dict(lens = lens), dict(mask = mask)):
        varlen_loss = model(padded_tokens, **kwargs)
        varlen_loss.backward()
        assert torch.isfinite(varlen_loss)

    prompt = torch.randint(0, 256, (2, 13))
    prompt_lens = torch.tensor([5, 13])
    prompt_mask = lens_to_mask(prompt_lens, 13)

    out_sde = model.sample(seq_len = 20, prompt = prompt, steps = 4, sampler = 'sde')
    out_ode = model.sample(seq_len = 20, prompt = prompt, steps = 4, sampler = 'ode', filter_logits_fn = top_k, filter_kwargs = dict(k = 16), norm_pred_embed = not norm_pred_embed)
    out_varlen_lens = model.sample(seq_len = 12, prompt = prompt, prompt_lens = prompt_lens, steps = 4, sampler = 'ode')
    out_varlen_mask = model.sample(seq_len = 12, prompt = prompt, prompt_mask = prompt_mask, steps = 4, sampler = 'ode')
    assert out_sde.shape == out_ode.shape == (2, 20)
    assert out_varlen_lens.shape == out_varlen_mask.shape == (2, 12)

    if exists(block_size):
        flung.eval()
        clean_embed = torch.nn.functional.embedding(tokens, flung.embed_table)
        noisy_embed = clean_embed.lerp(torch.randn_like(clean_embed), 0.5)
        times = torch.full((2, 24), 0.5)
        pos = torch.cat((torch.arange(24), torch.arange(24)))

        train_block_ids = (torch.arange(24) + torch.tensor([[3], [7]]) % block_size) // block_size
        sample_mask = pad_right_at_dim(mask, block_size, value = True)
        sample_pos = exclusive_cumsum(sample_mask.long(), dim = -1)
        sample_block_ids = (sample_pos + (-lens[:, None]) % block_size) // block_size
        block_noise = torch.randn(2, block_size, 64)
        block_times = torch.full((2, block_size), 0.5)

        with torch.no_grad():
            dense_train = flung.denoise(noisy_embed, times, clean_embed, pos = pos, attn_mask = semi_ar_mask(train_block_ids, mask = mask, use_flex = False))
            flex_train = flung.denoise(noisy_embed, times, clean_embed, pos = pos, attn_mask = semi_ar_mask(train_block_ids, mask = mask, use_flex = True))
            dense_sample = flung.denoise(block_noise, block_times, clean_embed, pos = sample_pos, attn_mask = block_causal_mask(sample_block_ids, mask = sample_mask, use_flex = False))
            flex_sample = flung.denoise(block_noise, block_times, clean_embed, pos = sample_pos, attn_mask = block_causal_mask(sample_block_ids, mask = sample_mask, use_flex = True))

        assert (dense_train - flex_train).abs().max().item() < 1e-4
        assert (dense_sample - flex_sample).abs().max().item() < 1e-4

@param('lucid_beta', (False, True))
@param('chunk_size', (None, 16))
@param('polar_pos_emb', (False, True))
def test_lucid_attend(lucid_beta, chunk_size, polar_pos_emb):
    from torch_einops_utils.shape import shape
    from x_transformers import AutoregressiveWrapper

    torch.manual_seed(42)

    model = TransformerWrapper(
        num_tokens = 64,
        max_seq_len = 64,
        use_abs_pos_emb = False,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_kv_heads = 2,
            attn_dim_head = 16,
            rotary_pos_emb = not polar_pos_emb,
            polar_pos_emb = polar_pos_emb,
            attn_qk_rmsnorm = True,
            attn_lucid = True,
            attn_lucid_beta = lucid_beta,
            attn_lucid_chunk_size = chunk_size,
            verbose = False,
        )
    )

    tokens = torch.randint(0, 64, (2, 36))
    logits = model(tokens)
    logits.sum().backward()

    shape(logits, 'b n d', b = 2, n = 36, d = 64)
    assert_all_grads_finite(model)

    # cached vs uncached decode equivalence (1-token steps + multi-token chunk)

    model.eval()
    with torch.no_grad():
        full_logits = model(tokens)

        prefix_logits, cache = model(tokens[:, :20], return_intermediates = True)
        chunks = [prefix_logits]

        for t in range(20, 32):
            step_logits, cache = model(tokens[:, :t + 1], cache = cache, return_intermediates = True)
            chunks.append(step_logits[:, -1:])

        spec_logits, cache = model(tokens, cache = cache, cache_age = 4, return_intermediates = True)
        chunks.append(spec_logits[:, -4:])

        assert torch.allclose(full_logits, torch.cat(chunks, dim = 1), atol = 5e-4)

    # autoregressive generation parity and padded suffix non-leakage

    if lucid_beta and not exists(chunk_size) and not polar_pos_emb:
        ar = AutoregressiveWrapper(model)
        prompts = torch.randint(0, 64, (2, 12))

        torch.manual_seed(0)
        cached = ar.generate(prompts, seq_len = 8, temperature = 0., cache_kv = True)
        torch.manual_seed(0)
        uncached = ar.generate(prompts, seq_len = 8, temperature = 0., cache_kv = False)
        assert torch.equal(cached, uncached)

        other = tokens.clone()
        other[:, 20:] = (other[:, 20:] + 5) % 64
        mask = torch.ones((2, 36), dtype = torch.bool)
        mask[:, 20:] = False

        with torch.no_grad():
            assert torch.allclose(model(tokens, mask = mask)[:, :20], model(other, mask = mask)[:, :20], atol = 1e-5)

def test_custom_value_preconditioner():
    from einops import einsum
    from x_transformers import Encoder, LucidPreconditioner

    torch.manual_seed(0)
    tokens = torch.randint(0, 32, (2, 20))

    # 1. swap kernel_fn + key_norm_fn inside LucidPreconditioner (keeps triangular solve, chunking, beta, kv-cache)

    rbf_kernel = lambda qk, kk, scale: (-torch.cdist(qk, kk).pow(2) * 0.5 * scale).exp()
    l2_norm = lambda k: F.normalize(k, dim = -1)

    model_rbf = TransformerWrapper(
        num_tokens = 32, max_seq_len = 32,
        attn_layers = Decoder(
            dim = 64, depth = 2, heads = 4, attn_kv_heads = 2, rotary_pos_emb = True,
            attn_lucid = True, attn_lucid_beta = True, attn_lucid_chunk_size = 8,
            attn_lucid_kernel_fn = rbf_kernel, attn_lucid_key_norm_fn = l2_norm, verbose = False
        )
    )
    logits = model_rbf(tokens)
    logits.sum().backward()
    assert_all_grads_finite(model_rbf)

    model_rbf.eval()
    with torch.no_grad():
        full = model_rbf(tokens)
        p0, cache = model_rbf(tokens[:, :12], return_intermediates = True)
        steps = [p0]
        for t in range(12, 20):
            s, cache = model_rbf(tokens[:, :t + 1], cache = cache, return_intermediates = True)
            steps.append(s[:, -1:])
        assert torch.allclose(full, torch.cat(steps, dim = 1), atol = 5e-4)

    # 2. swap entire preconditioner with a plain callable (e.g. 1st-order Neumann) + cached decode parity

    def neumann(k, v):
        kn = F.normalize(k, dim = -1)
        lower = einsum(kn, kn, 'b h i d, b h j d -> b h i j').tril(-1)
        return v - 0.1 * einsum(lower, v, 'b h i j, b h j d -> b h i d')

    model_fn = TransformerWrapper(
        num_tokens = 32, max_seq_len = 32,
        attn_layers = Decoder(dim = 64, depth = 2, heads = 4, rotary_pos_emb = True, attn_value_preconditioner = neumann, verbose = False)
    )
    model_fn(tokens).sum().backward()
    assert_all_grads_finite(model_fn)

    model_fn.eval()
    with torch.no_grad():
        full = model_fn(tokens)
        p0, cache = model_fn(tokens[:, :12], return_intermediates = True)
        steps = [p0]
        for t in range(12, 20):
            s, cache = model_fn(tokens[:, :t + 1], cache = cache, return_intermediates = True)
            steps.append(s[:, -1:])
        assert torch.allclose(full, torch.cat(steps, dim = 1), atol = 1e-5)

    # 3. learned nn.Module preconditioner is deep-copied per layer + bidirectional Encoder works without causal

    class LearnedPrecond(nn.Module):
        def __init__(self):
            super().__init__()
            self.alpha = nn.Parameter(torch.tensor(0.1))

        def forward(self, k, v):
            kn = F.normalize(k, dim = -1)
            gram = einsum(kn, kn, 'b h i d, b h j d -> b h i j')
            return v - self.alpha * einsum(gram, v, 'b h i j, b h j d -> b h i d')

    enc = Encoder(dim = 64, depth = 2, heads = 4, attn_value_preconditioner = LearnedPrecond(), verbose = False)
    preconds = [layer[1].attend.preconditioner for lt, layer in zip(enc.layer_types, enc.layers) if lt == 'a']
    assert preconds[0] is not preconds[1]
    assert isinstance(LucidPreconditioner(), nn.Module)

    enc(torch.randn(2, 16, 64)).sum().backward()
    assert_all_grads_finite(p.alpha for p in preconds)

def test_custom_flash_fn(monkeypatch):
    import x_transformers.attend.mps_flash as mps_flash_mod
    from x_transformers import Attend, tri_dao_flash_attn, mps_flash_attention

    calls = []

    def mock_triton(q, k, v, causal = False, sm_scale = None):
        calls.append('triton')
        return F.scaled_dot_product_attention(q, k, v, is_causal = causal, scale = sm_scale)

    def mock_tri_dao(q, k, v, softmax_scale = None, causal = False):
        calls.append('tri_dao')
        q, k, v = (rearrange(t, 'b n h d -> b h n d') for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, is_causal = causal, scale = softmax_scale)
        return rearrange(out, 'b h n d -> b n h d'), None

    tokens = torch.randint(0, 32, (2, 24))

    for name, fn, lucid in (
        ('triton',  mock_triton, False),
        ('triton',  mock_triton, True),
        ('tri_dao', tri_dao_flash_attn(mock_tri_dao), False),
        ('sdpa',    F.scaled_dot_product_attention, False),
    ):
        calls.clear()
        decoder_kwargs = dict(dim = 64, depth = 2, heads = 4, attn_kv_heads = 2, rotary_pos_emb = True, attn_lucid = lucid, verbose = False)

        torch.manual_seed(0)
        eager = TransformerWrapper(num_tokens = 32, max_seq_len = 32, attn_layers = Decoder(**decoder_kwargs))
        torch.manual_seed(0)
        plugged = TransformerWrapper(num_tokens = 32, max_seq_len = 32, attn_layers = Decoder(attn_flash_fn = fn, **decoder_kwargs))

        out_eager = eager(tokens)
        out_plugged = plugged(tokens)
        out_plugged.sum().backward()

        assert torch.allclose(out_eager, out_plugged, atol = 1e-5)
        assert_all_grads_finite(plugged)

        if name != 'sdpa':
            assert calls == [name, name]

    # fail-fast backend availability guards

    q_cpu = torch.randn(1, 2, 8, 16)
    with pytest.raises(AssertionError):
        mps_flash_attention(q_cpu, q_cpu, q_cpu)

    monkeypatch.setattr(mps_flash_mod, 'is_mps_flash_available', lambda: False)
    with pytest.raises(AssertionError):
        Attend(flash_fn = mps_flash_attention)

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.delenv('TRITON_INTERPRET', raising = False)

    def fake_triton(q, k, v, causal = False):
        return v
    fake_triton.__module__ = 'triton.runtime.jit'

    def fake_flash_attn(q, k, v, causal = False):
        return v
    fake_flash_attn.__module__ = 'flash_attn.flash_attn_interface'

    for call in (
        lambda: tri_dao_flash_attn(),
        lambda: Attend(flash_fn = fake_flash_attn),
        lambda: Attend(flash_fn = fake_triton),
        lambda: Attend(flash = True, flash_pack_seq = True),
    ):
        with pytest.raises(AssertionError):
            call()

def test_cached_inference_past_max_seq_len_and_chunk_boundaries():
    from x_transformers.autoregressive_wrapper import AutoregressiveWrapper

    torch.manual_seed(0)
    max_seq_len = 16

    configs = (
        dict(polar_pos_emb = True, attn_lucid = True),
        dict(polar_pos_emb = True, attn_lucid = True, attn_lucid_chunk_size = 8),
        dict(rotary_pos_emb = True, attn_lucid = True, attn_lucid_chunk_size = 8),
        dict(attn_use_rel_proj_pos_bias = True, attn_rel_proj_max_dist = 32),
        dict(attn_use_rel_proj_pos_bias = True, attn_rel_proj_max_dist = 32, attn_lucid = True, attn_lucid_chunk_size = 8),
    )

    for cfg in configs:
        model = AutoregressiveWrapper(
            TransformerWrapper(
                num_tokens = 32,
                max_seq_len = max_seq_len,
                attn_layers = Decoder(dim = 32, depth = 2, heads = 4, verbose = False, **cfg)
            )
        ).eval()

        assert model.net.can_cache_kv_outside_max_seq_len

        # 1. extrapolated cached decode past max_seq_len matches non-cached full pass

        seq = torch.randint(0, 32, (2, 24))
        with torch.no_grad():
            full_logits = model.net(seq)
            _, cache = model.net(seq[:, :max_seq_len], return_intermediates = True)
            for t in range(max_seq_len, seq.shape[1]):
                step_logits, cache = model.net(seq[:, :t + 1], cache = cache, return_intermediates = True)
                assert torch.allclose(step_logits[:, -1], full_logits[:, t], atol = 1e-4)

        # 2. truncated sliding-window decode keeps positions strictly monotonic (never pinned at max_seq_len - 1)

        if cfg.get('attn_lucid') and (cfg.get('polar_pos_emb') or cfg.get('rotary_pos_emb')):
            prompt = torch.randint(0, 32, (1, max_seq_len))
            const_tok = torch.zeros((1, 1), dtype = torch.long)
            with torch.no_grad():
                _, cache = model.net(prompt, return_intermediates = True)
                for _ in range(2):
                    for inter in cache.attn_intermediates:
                        if inter.layer_type == 'a':
                            inter.cached_kv = [t[..., -(max_seq_len - 1):, :] for t in inter.cached_kv]
                    prompt = torch.cat((prompt[:, -(max_seq_len - 1):], const_tok), dim = -1)
                    _, cache = model.net(prompt, cache = cache, return_intermediates = True)

                cached_k = cache.attn_intermediates[0].cached_kv[0]
                assert not torch.allclose(cached_k[..., -1, :], cached_k[..., -2, :], atol = 1e-4)

    # 3. multi-token speculative decode step crossing a lucid chunk boundary

    spec_model = TransformerWrapper(
        num_tokens = 32,
        max_seq_len = 32,
        attn_layers = Decoder(dim = 32, depth = 2, heads = 4, polar_pos_emb = True, attn_lucid = True, attn_lucid_chunk_size = 8, verbose = False)
    ).eval()
    seq = torch.randint(0, 32, (2, 18))
    with torch.no_grad():
        full_logits = spec_model(seq)
        _, cache = spec_model(seq[:, :15], return_intermediates = True)
        step_logits, _ = spec_model(seq, cache = cache, cache_age = 3, return_intermediates = True)
        assert torch.allclose(step_logits, full_logits[:, 15:18], atol = 1e-4)

    # 4. qkvo_rope with mem_kv + rel_proj_pos_bias + flash = True falls back cleanly without asserting

    qkvo_model = TransformerWrapper(
        num_tokens = 32,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 32, depth = 1, heads = 4,
            rotary_pos_emb = True, attn_qkvo_rope = True, attn_num_mem_kv = 2,
            attn_use_rel_proj_pos_bias = True, attn_rel_proj_max_dist = 32, attn_flash = True,
            verbose = False
        )
    ).eval()
    with torch.no_grad():
        assert torch.isfinite(qkvo_model(torch.randint(0, 32, (2, 12)))).all()

@param('fp64', (False, True))
@param('head_kwargs', (
    dict(euclidean_logits = True),
    dict(euclidean_logits = True, logits_head_kwargs = dict(squared = True)),
    dict(euclidean_logits = True, logits_head_kwargs = dict(antipodal = True)),
    dict(minkowski_logits = True),
    dict(minkowski_logits = True, logits_head_kwargs = dict(curvature = 4., learned_curvature = True)),
    dict(minkowski_logits = True, logits_head_kwargs = dict(curvature = 4., squared = True)),
    dict(minkowski_logits = True, logits_head_kwargs = dict(curvature = 1., antipodal = True, learned_curvature = True)),
))
def test_euclidean_and_minkowski_logits(head_kwargs, fp64):
    from x_transformers import EuclideanLinear, MinkowskiLinear

    model = TransformerWrapper(
        num_tokens = 64,
        max_seq_len = 16,
        attn_layers = Decoder(dim = 32, depth = 2, heads = 4, rotary_pos_emb = True),
        **head_kwargs
    )

    if fp64:
        model.token_emb.double()
        model.to_logits.double()

    x = torch.randint(0, 64, (2, 10))
    logits = model(x)
    assert logits.shape == (2, 10, 64)
    assert torch.isfinite(logits).all()

    logits.sum().backward()
    if fp64:
        assert model.token_emb.emb.weight.grad.dtype == torch.float64
    assert_all_grads_finite(model)

    # verify MinkowskiLinear smoothly converges to EuclideanLinear as c -> 0+

    dtype = torch.float64 if fp64 else torch.float32
    euc = EuclideanLinear(32, 16).to(dtype)
    mink = MinkowskiLinear(32, 16, curvature = 1e-5, curvature_eps = 1e-8).to(dtype)
    with torch.no_grad():
        mink.weight.copy_(euc.weight)
        mink.scale.copy_(euc.scale)

    h = torch.randn(4, 32, dtype = dtype)
    out = mink(h)
    assert out.dtype == dtype and torch.allclose(out, euc(h), atol = 1e-4, rtol = 1e-4)

@param('dtype', (torch.float32, torch.float64))
def test_minkowski_embedding_maps(dtype):
    from x_transformers import EuclideanEmbedding, MinkowskiEmbedding
    from x_transformers.spaces import expmap_0_spatial, logmap_0_spatial

    tangent = torch.randn(4, 32, dtype = dtype) * 0.5
    recovered = logmap_0_spatial(expmap_0_spatial(tangent, 2.0), 2.0)
    assert recovered.dtype == dtype and torch.allclose(recovered, tangent, atol = 1e-5, rtol = 1e-5)

    # exact Euclidean identity & finite curvature gradient at c = 0
    for fn in (expmap_0_spatial, logmap_0_spatial):
        t_in = tangent.clone().requires_grad_(True)
        c_zero = torch.tensor(0., dtype = dtype, requires_grad = True)
        mapped = fn(t_in, c_zero)
        assert mapped.dtype == dtype and torch.allclose(mapped, t_in, atol = 1e-6)
        mapped.square().sum().backward()
        assert_all_grads_finite((t_in, c_zero))

    for mode in ('expmap', 'logmap'):
        euc_emb = EuclideanEmbedding(32, 16).to(dtype)
        mink_emb = MinkowskiEmbedding(32, 16, mode = mode, curvature = 1e-5, curvature_eps = 1e-8).to(dtype)
        with torch.no_grad():
            mink_emb.emb.weight.copy_(euc_emb.emb.weight)

        ids = torch.randint(0, 16, (2, 8))
        assert torch.allclose(mink_emb(ids), euc_emb(ids), atol = 1e-4, rtol = 1e-4)

@param('space_kwargs', (
    dict(hyperspherical_embed = True),
    dict(hyperspherical_logits = True, logits_head_kwargs = dict(bias = True)),
    dict(euclidean_embed = True),
    dict(minkowski_embed = True),
    dict(minkowski_embed = True, embed_kwargs = dict(mode = 'expmap', curvature = 2., learned_curvature = True)),
    dict(minkowski_embed = True, embed_kwargs = dict(mode = 'logmap', curvature = 2., learned_curvature = True)),
    dict(embed_space = 'hyperspherical', logit_space = 'euclidean'),
    dict(embed_space = 'minkowski', embed_kwargs = dict(mode = 'expmap'), logit_space = 'euclidean', logits_head_kwargs = dict(squared = True)),
    dict(minkowski_embed = True, embed_kwargs = dict(mode = 'logmap', curvature = 0.5), minkowski_logits = True, logits_head_kwargs = dict(curvature = 2., squared = True)),
))
def test_custom_embedding_and_logit_spaces(space_kwargs):
    from x_transformers import SPACES

    model = TransformerWrapper(
        num_tokens = 64,
        max_seq_len = 16,
        attn_layers = Decoder(dim = 32, depth = 2, heads = 4, rotary_pos_emb = True),
        **space_kwargs
    )

    assert isinstance(model.token_emb, SPACES[model.embed_space].embed_cls)
    expected_logits_cls = nn.Linear if model.logit_space == 'linear' else SPACES[model.logit_space].logits_cls
    assert isinstance(model.to_logits, expected_logits_cls)

    logits = model(torch.randint(0, 64, (2, 10)))
    assert logits.shape == (2, 10, 64)
    assert torch.isfinite(logits).all()

    logits.sum().backward()
    assert_all_grads_finite(model)

@param('tied_kwargs', (
    dict(hyperspherical_embed = True),
    dict(hyperspherical_logits = True, logits_head_kwargs = dict(bias = True)),
    dict(embed_space = 'hyperspherical'),
    dict(euclidean_embed = True),
    dict(euclidean_logits = True, logits_head_kwargs = dict(squared = True)),
    dict(minkowski_embed = True),
    dict(minkowski_embed = True, embed_kwargs = dict(mode = 'expmap', curvature = 2., learned_curvature = True), logits_head_kwargs = dict(squared = True)),
    dict(minkowski_embed = True, embed_kwargs = dict(mode = 'logmap', curvature = 2., learned_curvature = True)),
    dict(minkowski_logits = True, logits_head_kwargs = dict(curvature = 2., learned_curvature = True, squared = True)),
    dict(embed_space = 'minkowski', logit_space = 'minkowski', embed_kwargs = dict(curvature = 2., mode = 'expmap'), logits_head_kwargs = dict(curvature = 2., squared = False)),
    dict(custom_space = 'hyperspherical'),
    dict(custom_space = 'euclidean', logits_head_kwargs = dict(squared = True)),
    dict(custom_space = 'minkowski', logits_head_kwargs = dict(squared = True)),
))
def test_tied_embedding_mirrors_space(tied_kwargs):
    from copy import deepcopy
    from x_transformers import SPACES

    kwargs = dict(tied_kwargs, tie_embedding = True)
    custom = kwargs.pop('custom_space', None)

    if exists(custom):
        emb_extra = dict(mode = 'expmap', curvature = 2., learned_curvature = True) if custom == 'minkowski' else dict()
        kwargs['token_emb'] = SPACES[custom].embed_cls(32, 64, **emb_extra)

    model = TransformerWrapper(
        num_tokens = 64,
        max_seq_len = 16,
        attn_layers = Decoder(dim = 32, depth = 2, heads = 4, rotary_pos_emb = True),
        **kwargs
    )

    space = model.embed_space
    entry = SPACES[space]

    assert space == model.logit_space
    assert model.tie_embedding
    assert isinstance(model.token_emb, entry.embed_cls)
    assert isinstance(model.to_logits, entry.logits_cls)
    assert not exists(model.to_logits.weight)

    if space == 'hyperspherical':
        assert torch.allclose(model.token_emb.embedding_weight().norm(dim = -1), torch.ones(64), atol = 1e-5)
    elif space == 'minkowski':
        assert not exists(model.to_logits.raw_curvature)
        assert torch.allclose(model.to_logits.curvature, model.token_emb.curvature)

    # verify logits match a standalone head using token_emb.embedding_weight()

    hidden = torch.randn(2, 6, 32)
    with torch.no_grad():
        if space == 'hyperspherical':
            ref_kwargs = dict(bias = exists(model.to_logits.bias))
        else:
            ref_kwargs = dict(squared = model.to_logits.squared)
            if space == 'minkowski':
                ref_kwargs['curvature'] = model.token_emb.curvature.item()

        ref = entry.logits_cls(32, 64, **ref_kwargs)
        ref.weight.copy_(model.token_emb.embedding_weight())
        ref.scale.copy_(model.to_logits.scale)
        if exists(ref.bias):
            ref.bias.copy_(model.to_logits.bias)

        assert torch.allclose(model.to_logits(hidden), ref(hidden), atol = 1e-5, rtol = 1e-5)

    # verify gradients, non-duplicated state_dict, and deepcopy independence

    logits = model(torch.randint(0, 64, (2, 10)))
    assert logits.shape == (2, 10, 64)
    assert torch.isfinite(logits).all()

    logits.sum().backward()
    assert_all_grads_finite(model)

    state = model.state_dict()
    assert 'to_logits.weight' not in state and 'to_logits.raw_curvature' not in state

    cloned = deepcopy(model)
    cloned.load_state_dict(state)
    with torch.no_grad():
        cloned.token_emb.emb.weight.add_(1.0)
        assert not torch.allclose(cloned.to_logits(hidden), model.to_logits(hidden))

def test_register_poincare_space():
    import math
    from x_transformers import TokenEmbedding, MetricLinear, SPACES, register_space

    dec = lambda: Decoder(dim = 32, depth = 2, heads = 4, rotary_pos_emb = True)

    # custom Poincare ball B^d_c space via TokenEmbedding + MetricLinear

    def poincare_expmap_0(tangent, curvature, eps = 1e-5):
        sqrt_c = math.sqrt(curvature)
        norm = tangent.norm(dim = -1, keepdim = True).clamp(min = eps)
        radius = torch.tanh(sqrt_c * norm).clamp(max = 1. - eps)
        return (radius / (sqrt_c * norm)) * tangent

    def poincare_dist(x, y, curvature, eps = 1e-6):
        x_sq = reduce(x.square(), '... d -> ... 1', 'sum')
        y_sq = reduce(y.square(), 'n d -> n', 'sum')
        sq_diff = (x_sq + y_sq - 2. * F.linear(x, y)).clamp(min = 0.)
        denom = ((1. - curvature * x_sq) * (1. - curvature * y_sq)).clamp(min = eps)
        return (2. / math.sqrt(curvature)) * torch.asinh(((curvature * sq_diff / denom) + eps).sqrt())

    class PoincareLinear(MetricLinear):
        space = 'poincare'

        def __init__(self, dim, dim_out, *, curvature = 1., **kwargs):
            super().__init__(dim, dim_out, **kwargs)
            self.curvature = curvature
            self.input_scale = dim ** -0.5

        def score(self, hidden, weight):
            x_ball = poincare_expmap_0(hidden * self.input_scale, self.curvature)
            w_ball = weight if exists(self.weight_fn) else poincare_expmap_0(weight, self.curvature)
            return -poincare_dist(x_ball, w_ball, self.curvature)

    class PoincareEmbedding(TokenEmbedding):
        space = 'poincare'
        tied_logits_cls = PoincareLinear

        def __init__(self, dim, num_tokens, *, curvature = 1.):
            super().__init__(dim, num_tokens, init_std = dim ** -0.5)
            self.curvature = curvature
            self.init_()

        def embedding_weight(self):
            return poincare_expmap_0(self.emb.weight, self.curvature)

        def to_tied_logits(self, dim, logits_dim, *, scale = None, **kwargs):
            return super().to_tied_logits(dim, logits_dim, scale = scale, curvature = self.curvature, **kwargs)

        def forward(self, token_ids):
            return poincare_expmap_0(self.emb(token_ids.long()), self.curvature)

    register_space('poincare', PoincareEmbedding, PoincareLinear, shared_tied_kwargs = ('curvature',))
    try:
        tied = TransformerWrapper(
            num_tokens = 64,
            max_seq_len = 16,
            attn_layers = dec(),
            embed_space = 'poincare',
            tie_embedding = True,
            logits_head_kwargs = dict(curvature = 2.)
        )
        assert isinstance(tied.token_emb, PoincareEmbedding)
        assert isinstance(tied.to_logits, PoincareLinear)
        assert tied.token_emb.curvature == 2.
        assert tied.to_logits.curvature == 2.
        assert not exists(tied.to_logits.weight)
        assert (2. * reduce(tied.token_emb.embedding_weight().square(), 'n d -> n', 'sum') < 1.).all()

        out = tied(torch.randint(0, 64, (2, 8)))
        assert out.shape == (2, 8, 64)
        assert torch.isfinite(out).all()

        out.sum().backward()
        assert_all_grads_finite(tied)

        untied = TransformerWrapper(
            num_tokens = 64,
            max_seq_len = 16,
            attn_layers = dec(),
            embed_space = 'poincare',
            logit_space = 'poincare'
        )
        assert exists(untied.to_logits.weight)
        assert torch.isfinite(untied(torch.randint(0, 64, (2, 8)))).all()
    finally:
        SPACES.pop('poincare', None)

def test_tied_space_conflicts_and_wrappers():
    from x_transformers import MinkowskiEmbedding
    from x_transformers.full_bandwidth import FullBandwidth

    dec = lambda: Decoder(dim = 32, depth = 2, heads = 4, rotary_pos_emb = True)

    # conflicting spaces, curvatures, or mismatched emb_dim under tie_embedding must raise

    for bad_kwargs in (
        dict(minkowski_embed = True, euclidean_logits = True),
        dict(hyperspherical_embed = True, euclidean_logits = True),
        dict(minkowski_embed = True, minkowski_logits = True, embed_kwargs = dict(curvature = 1.), logits_head_kwargs = dict(curvature = 2.)),
        dict(token_emb = MinkowskiEmbedding(32, 64, curvature = 1.), logits_head_kwargs = dict(curvature = 2.)),
        dict(emb_dim = 16, minkowski_embed = True),
    ):
        with pytest.raises(AssertionError):
            TransformerWrapper(num_tokens = 64, max_seq_len = 16, attn_layers = dec(), tie_embedding = True, **bad_kwargs)

    # FullBandwidth with tied non-linear spaces

    for space_name in ('hyperspherical', 'euclidean', 'minkowski'):
        net = TransformerWrapper(
            num_tokens = 32,
            max_seq_len = 16,
            post_emb_norm = True,
            attn_layers = Decoder(dim = 32, depth = 2, heads = 4, depth_scale_residual = True),
            embed_space = space_name,
            tie_embedding = True
        )
        loss = FullBandwidth(net, temporal_parallel_passes = 2)(torch.randint(0, 32, (2, 8)))
        assert torch.isfinite(loss)
        loss.backward()

    # XTransformer tie_token_emb with tied linear, hyperspherical, and minkowski spaces

    for space_name in ('linear', 'hyperspherical', 'minkowski'):
        xt = XTransformer(
            dim = 32,
            enc_num_tokens = 64, enc_depth = 1, enc_heads = 4, enc_max_seq_len = 16, enc_embed_space = space_name,
            dec_num_tokens = 64, dec_depth = 1, dec_heads = 4, dec_max_seq_len = 16, dec_embed_space = space_name,
            dec_tie_embedding = True, tie_token_emb = True
        )
        assert xt.decoder.net.token_emb is xt.encoder.token_emb

        if space_name == 'linear':
            hidden = torch.randn(2, 4, 32)
            with torch.no_grad():
                xt.encoder.token_emb.emb.weight.add_(1.0)
                expected = F.linear(hidden, xt.encoder.token_emb.embedding_weight()) * xt.decoder.net.tie_embedding_scale
                assert torch.allclose(xt.decoder.net.to_logits(hidden), expected)
        else:
            assert torch.allclose(xt.decoder.net.to_logits.resolved_weight(), xt.encoder.token_emb.embedding_weight())

        loss = xt(torch.randint(0, 64, (2, 8)), torch.randint(0, 64, (2, 8)))
        assert torch.isfinite(loss)
        loss.backward()

    with pytest.raises(AssertionError):
        XTransformer(
            dim = 32,
            enc_num_tokens = 64, enc_depth = 1, enc_heads = 4, enc_max_seq_len = 16,
            dec_num_tokens = 64, dec_depth = 1, dec_heads = 4, dec_max_seq_len = 16,
            dec_minkowski_embed = True, tie_token_emb = True
        )

def test_distance_backends_and_parity(monkeypatch):
    from x_transformers import (
        EuclideanLinear,
        MinkowskiLinear,
        euclidean_dist,
        antipodal_euclidean_sim,
        minkowski_dist,
        minkowski_sim,
        antipodal_minkowski_sim,
        get_distance_backend,
        set_distance_backend,
        use_distance_backend,
        is_mps_flash_available,
        is_triton_flash_available
    )
    from x_transformers.spaces import asinh_over_x, minkowski_hyp_term, qk_dot_and_norms, resolve_distance_backend

    # backend selection, context manager, and env override

    assert get_distance_backend() == 'auto'
    with use_distance_backend('cpu'):
        assert get_distance_backend() == 'cpu'
        assert resolve_distance_backend(torch.device('cpu')) == 'cpu'
    assert get_distance_backend() == 'auto'

    monkeypatch.setenv('X_TRANSFORMERS_DISTANCE_BACKEND', 'cpu')
    assert get_distance_backend() == 'cpu'
    monkeypatch.delenv('X_TRANSFORMERS_DISTANCE_BACKEND')
    set_distance_backend('auto')

    devices = [torch.device('cpu')]
    if is_mps_flash_available():
        devices.append(torch.device('mps'))
    if torch.cuda.is_available() and is_triton_flash_available():
        devices.append(torch.device('cuda'))

    torch.manual_seed(0)
    x_cpu, w_cpu = torch.randn(2, 12, 32), torch.randn(24, 32)
    q_cpu, k_cpu = torch.randn(2, 4, 10, 16), torch.randn(2, 4, 10, 16)
    c_heads_cpu = torch.tensor([0.2, 0.8, 1.5, 3.0])

    # fp64 reference for Minkowski geodesic & squared distance with learned curvature

    x64 = x_cpu.double().requires_grad_(True)
    w64 = w_cpu.double().requires_grad_(True)
    c64 = torch.tensor(1.5, dtype = torch.float64, requires_grad = True)

    x64_sq = reduce(x64.square(), '... d -> ... 1', 'sum')
    w64_sq = reduce(w64.square(), 'n d -> n', 'sum')
    hyp64 = minkowski_hyp_term(x64_sq, w64_sq, c64)
    d2_64 = (2. * (hyp64 - F.linear(x64, w64))).clamp(min = 0.)
    dl64 = (d2_64 + 1e-8).sqrt()
    out64 = dl64 * asinh_over_x(0.5 * c64.sqrt() * dl64)

    g64 = torch.randn_like(out64)
    out64.backward(g64)

    xa64 = x_cpu.double().requires_grad_(True)
    wa64 = w_cpu.double().requires_grad_(True)
    xa_sq = reduce(xa64.square(), '... d -> ... 1', 'sum')
    wa_sq = reduce(wa64.square(), 'n d -> n', 'sum')
    dot64 = F.linear(xa64, wa64)
    antipodal64 = ((xa_sq + wa_sq + 2. * dot64).clamp(min = 0.) + 1e-6).sqrt() - ((xa_sq + wa_sq - 2. * dot64).clamp(min = 0.) + 1e-6).sqrt()
    antipodal64.backward(g64)

    xm64 = x_cpu.double().requires_grad_(True)
    wm64 = w_cpu.double().requires_grad_(True)
    cm64 = torch.tensor(1.5, dtype = torch.float64, requires_grad = True)
    xm_sq = reduce(xm64.square(), '... d -> ... 1', 'sum')
    wm_sq = reduce(wm64.square(), 'n d -> n', 'sum')
    hypm64 = minkowski_hyp_term(xm_sq, wm_sq, cm64)
    dotm64 = F.linear(xm64, wm64)
    dp64 = ((2. * (hypm64 + dotm64)).clamp(min = 0.) + 1e-6).sqrt()
    dm64 = ((2. * (hypm64 - dotm64)).clamp(min = 0.) + 1e-6).sqrt()
    antipodal_mink64 = dp64 * asinh_over_x(0.5 * cm64.sqrt() * dp64) - dm64 * asinh_over_x(0.5 * cm64.sqrt() * dm64)
    antipodal_mink64.backward(g64)

    for dev in devices:
        backends = ['torch', 'cpu']
        if dev.type == 'mps':
            backends.append('mps')
        elif dev.type == 'cuda':
            backends.append('triton')

        for bk in backends:
            x = x_cpu.clone().to(dev).requires_grad_(True)
            w = w_cpu.clone().to(dev).requires_grad_(True)
            c = torch.tensor(1.5, device = dev, requires_grad = True)

            out = minkowski_dist(x, w, c, squared = False, backend = bk)
            assert out.device.type == dev.type
            out.backward(g64.float().to(dev))

            assert torch.allclose(out.detach().cpu(), out64.detach().float(), atol = 2e-4, rtol = 2e-4)
            assert torch.allclose(x.grad.cpu(), x64.grad.float(), atol = 2e-4, rtol = 2e-4)
            assert torch.allclose(w.grad.cpu(), w64.grad.float(), atol = 2e-4, rtol = 2e-4)
            assert torch.allclose(c.grad.cpu(), c64.grad.float(), atol = 2e-4, rtol = 2e-4)

            c_zero_d = torch.tensor(0., device = dev, requires_grad = True)
            minkowski_dist(x.detach(), w.detach(), c_zero_d, squared = False, backend = bk).mul(g64.float().to(dev)).sum().backward()
            assert torch.isfinite(c_zero_d.grad) and c_zero_d.grad.abs() > 0

            mink_sq = minkowski_dist(x.detach(), w.detach(), 1.5, squared = True, backend = bk)
            assert torch.allclose(mink_sq.cpu(), d2_64.detach().float(), atol = 2e-4, rtol = 2e-4)

            euc_sq = euclidean_dist(x.detach(), w.detach(), squared = True, backend = bk)
            euc_l2 = euclidean_dist(x.detach(), w.detach(), squared = False, backend = bk)
            assert torch.allclose(euc_l2.square(), euc_sq + 1e-8, atol = 1e-4, rtol = 1e-4)

            xa = x_cpu.clone().to(dev).requires_grad_(True)
            wa = w_cpu.clone().to(dev).requires_grad_(True)
            anti = antipodal_euclidean_sim(xa, wa, backend = bk)
            anti.backward(g64.float().to(dev))
            assert torch.allclose(anti.detach().cpu(), antipodal64.detach().float(), atol = 2e-4, rtol = 2e-4)
            assert torch.allclose(xa.grad.cpu(), xa64.grad.float(), atol = 2e-4, rtol = 2e-4)
            assert torch.allclose(wa.grad.cpu(), wa64.grad.float(), atol = 2e-4, rtol = 2e-4)

            xm = x_cpu.clone().to(dev).requires_grad_(True)
            wm = w_cpu.clone().to(dev).requires_grad_(True)
            cm = torch.tensor(1.5, device = dev, requires_grad = True)
            anti_m = antipodal_minkowski_sim(xm, wm, cm, backend = bk)
            anti_m.backward(g64.float().to(dev))
            assert torch.allclose(anti_m.detach().cpu(), antipodal_mink64.detach().float(), atol = 2e-4, rtol = 2e-4)
            assert torch.allclose(xm.grad.cpu(), xm64.grad.float(), atol = 2e-4, rtol = 2e-4)
            assert torch.allclose(wm.grad.cpu(), wm64.grad.float(), atol = 2e-4, rtol = 2e-4)
            assert torch.allclose(cm.grad.cpu(), cm64.grad.float(), atol = 2e-4, rtol = 2e-4)

            c_zero_a = torch.tensor(0., device = dev, requires_grad = True)
            anti_m_zero = antipodal_minkowski_sim(xm.detach(), wm.detach(), c_zero_a, backend = bk)
            assert torch.allclose(anti_m_zero, antipodal_euclidean_sim(xm.detach(), wm.detach(), backend = bk), atol = 1e-4, rtol = 1e-4)
            anti_m_zero.mul(g64.float().to(dev)).sum().backward()
            assert torch.isfinite(c_zero_a.grad) and c_zero_a.grad.abs() > 0

            q = q_cpu.clone().to(dev).requires_grad_(True)
            k = k_cpu.clone().to(dev).requires_grad_(True)
            ch = c_heads_cpu.clone().to(dev).requires_grad_(True)
            minkowski_sim(q, k, ch, backend = bk).sum().backward()
            assert_all_grads_finite((q, k, ch))

            sim_zero = minkowski_sim(q.detach(), k.detach(), 0., backend = bk)
            assert torch.allclose(sim_zero, -0.5 * euclidean_dist(q.detach(), k.detach(), squared = True, backend = bk), atol = 1e-4, rtol = 1e-4)

            assert euclidean_dist(x_cpu[0, 0].to(dev), w.detach(), backend = bk).shape == (24,)

        # MinkowskiLinear honors forced cpu override while preserving input device

        head = MinkowskiLinear(32, 24, curvature = 1.5, learned_curvature = True, distance_backend = 'cpu').to(dev)
        h_in = x_cpu.clone().to(dev).requires_grad_(True)
        logits = head(h_in)

        assert logits.device.type == dev.type
        assert torch.isfinite(logits).all()

        logits.sum().backward()
        assert_all_grads_finite((h_in, head.raw_curvature))

        euc_head = EuclideanLinear(32, 24, antipodal = True, distance_backend = 'cpu').to(dev)
        h_euc = x_cpu.clone().to(dev).requires_grad_(True)
        euc_logits = euc_head(h_euc)
        assert euc_logits.device.type == dev.type and torch.isfinite(euc_logits).all()
        euc_logits.sum().backward()
        assert_all_grads_finite((h_euc, euc_head.weight))

    dot, q_sq, k_sq = qk_dot_and_norms(q_cpu, k_cpu)
    assert dot.shape == (2, 4, 10, 10) and q_sq.shape == (2, 4, 10, 1) and k_sq.shape == (2, 4, 1, 10)

def test_custom_final_norm_with_hyperbolic():
    from x_transformers import RMSNorm
    from x_transformers.spaces import compute_dtype, inv_softplus

    class RadialRMSNorm(Module):
        def __init__(self, dim, unit_offset = False):
            super().__init__()
            self.dim = dim
            self.rmsnorm = RMSNorm(dim, unit_offset = unit_offset)
            self.to_radius = nn.Linear(dim + 1, 1)
            nn.init.zeros_(self.to_radius.weight)
            nn.init.constant_(self.to_radius.bias, inv_softplus(1.))

        def forward(self, x):
            h_dir = self.rmsnorm(x)
            rms = (reduce(x.to(compute_dtype(x)).square(), '... d -> ... 1', 'mean') + 1e-12).sqrt()
            feat = torch.cat((h_dir * (self.dim ** -0.5), rms.log1p().to(x.dtype)), dim = -1)
            return h_dir * F.softplus(self.to_radius(feat))

    # module instance or callable

    for fn_arg in (RadialRMSNorm(32), RadialRMSNorm):
        model = TransformerWrapper(
            num_tokens = 64,
            max_seq_len = 16,
            attn_layers = Decoder(dim = 32, depth = 2, heads = 4, use_rmsnorm = True, rotary_pos_emb = True, final_norm = fn_arg),
            minkowski_embed = True,
            tie_embedding = True
        )
        assert isinstance(model.attn_layers.final_norm, RadialRMSNorm)
        logits = model(torch.randint(0, 64, (2, 8)))
        assert logits.shape == (2, 8, 64) and torch.isfinite(logits).all()
        logits.sum().backward()
        assert_all_grads_finite(model)

    # XTransformer & adaptive norm

    xt = XTransformer(
        dim = 32,
        enc_num_tokens = 64, enc_depth = 1, enc_heads = 4, enc_max_seq_len = 16,
        dec_num_tokens = 64, dec_depth = 1, dec_heads = 4, dec_max_seq_len = 16,
        dec_minkowski_embed = True, dec_tie_embedding = True, dec_final_norm = RadialRMSNorm(32)
    )
    assert isinstance(xt.decoder.net.attn_layers.final_norm, RadialRMSNorm)
    xt(torch.randint(0, 64, (2, 8)), torch.randint(0, 64, (2, 8))).backward()
    assert_all_grads_finite(xt)

    cond_dec = Decoder(dim = 32, depth = 1, heads = 4, use_adaptive_rmsnorm = True, dim_condition = 16, final_norm = RadialRMSNorm(32))
    out = cond_dec(torch.randn(2, 6, 32), condition = torch.randn(2, 16))
    assert out.shape == (2, 6, 32) and torch.isfinite(out).all()

@param('wrapper_type', ('autoregressive', 'xl', 'full_bandwidth'))
@param('seq_len', (6, 32))
def test_generate_pads_after_eos(wrapper_type, seq_len):
    from x_transformers import AutoregressiveWrapper
    from x_transformers.xl_autoregressive_wrapper import XLAutoregressiveWrapper
    from x_transformers.full_bandwidth import FullBandwidth

    torch.manual_seed(0)

    eos_token, pad_value = 7, 0

    model = TransformerWrapper(
        num_tokens = 8,
        max_seq_len = 64,
        tie_embedding = True,
        post_emb_norm = True,
        attn_layers = Decoder(
            dim = 32,
            depth = 1,
            heads = 2,
            rotary_pos_emb = True,
            depth_scale_residual = True
        )
    )

    wrapper_klass = dict(
        autoregressive = AutoregressiveWrapper,
        xl = XLAutoregressiveWrapper,
        full_bandwidth = FullBandwidth
    )[wrapper_type]
    wrapper = wrapper_klass(model, pad_value = pad_value)

    # an eos token in the prompt does not end the generation

    prompts = torch.tensor([[eos_token, 1, 2, 3]] * 4)

    generate = with_seed(1)(wrapper.generate)
    generate_kwargs = dict(filter_logits_fn = lambda logits: logits)

    out = generate(prompts, seq_len, **generate_kwargs)
    eos_out = generate(prompts, seq_len, eos_token = eos_token, **generate_kwargs)

    # tokens up to the first eos are kept, the rest is padded, and decoding stops once every sequence has ended

    lens = [seq.index(eos_token) + 1 if eos_token in seq else seq_len for seq in out.tolist()]
    assert len(set(lens)) > 1

    expected = out[:, :max(lens)]

    for seq, seq_len in zip(expected, lens):
        seq[seq_len:] = pad_value

    assert torch.equal(eos_out, expected)

@param('silu_values', (False, True))
@param('value_activation', (None, F.gelu, nn.PReLU(4)))
def test_value_activation(silu_values, value_activation):
    if silu_values and value_activation is not None:
        with pytest.raises(AssertionError):
            Decoder(dim = 32, depth = 1, heads = 4, attn_silu_values = True, attn_value_activation = value_activation)
        return

    model = TransformerWrapper(
        num_tokens = 64,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 32,
            depth = 2,
            heads = 4,
            rotary_pos_emb = True,
            attn_silu_values = silu_values,
            attn_value_activation = value_activation
        )
    )

    x = torch.randint(0, 64, (2, 16))
    logits = model(x)
    logits.sum().backward()

    model.eval()
    with torch.no_grad():
        full = model(x)
        _, cache = model(x[:, :-1], return_intermediates = True)
        cached, _ = model(x, cache = cache, return_intermediates = True)

    assert torch.allclose(full[:, -1:], cached[:, -1:], atol = 1e-5)

def test_qk_deltas_before_rope():
    torch.manual_seed(0)

    # issue #319: only_cross with cross_attn_dim_head and rotary_pos_emb

    attn = AttentionLayers(
        dim = 64,
        depth = 1,
        heads = 8,
        cross_attn_dim_head = 8,
        cross_attend = True,
        only_cross = True,
        ff_dropout = 0.1,
        rotary_pos_emb = True,
        ff_mult = 8
    )

    attn.eval()

    x = torch.zeros(2, 6, 64)
    context = torch.zeros(2, 8, 64)
    context_pos = torch.arange(8)

    q_delta = torch.randn(2, 6, 64, requires_grad = True)
    k_delta = torch.randn(2, 8, 64, requires_grad = True)

    out, inter = attn(
        x,
        context = context,
        context_pos = context_pos,
        cross_attn_q_deltas = q_delta,
        cross_attn_k_deltas = k_delta,
        return_hiddens = True
    )

    assert out.shape == (2, 6, 64)
    out.sum().backward()
    assert torch.isfinite(q_delta.grad).all() and torch.isfinite(k_delta.grad).all()

    # verify deltas are added before RoPE and are distinct per head

    q_freqs, _ = attn.rotary_pos_emb(torch.arange(6))
    k_freqs, _ = attn.rotary_pos_emb(context_pos)

    q_heads = apply_rotary_pos_emb(rearrange(q_delta.detach(), 'b n (h d) -> b h n d', h = 8), q_freqs)
    k_heads = apply_rotary_pos_emb(rearrange(k_delta.detach(), 'b n (h d) -> b h n d', h = 8), k_freqs)
    expected_logits = einsum(q_heads, k_heads, 'b h i d, b h j d -> b h i j') * (8 ** -0.5)

    assert torch.allclose(inter.attn_intermediates[0].pre_softmax_attn, expected_logits, atol = 1e-5)

    # multi-layer self + cross attention with stacked 4D deltas, per-layer tuple, and kv cache

    model = TransformerWrapper(
        num_tokens = 64,
        max_seq_len = 32,
        attn_layers = Decoder(
            dim = 32,
            depth = 2,
            heads = 4,
            cross_attend = True,
            rotary_pos_emb = True
        )
    )
    model.eval()

    tokens = torch.randint(0, 64, (2, 10))
    ctx = torch.randn(2, 12, 32)
    ctx_pos = torch.arange(12)

    sa_q = torch.randn(2, 2, 10, 4 * 64)
    sa_k = (torch.randn(2, 10, 4 * 64), None)
    ca_q = torch.randn(2, 2, 10, 4 * 64)
    ca_k = torch.randn(2, 2, 12, 4 * 64)

    with torch.no_grad():
        baseline_out = model(tokens, context = ctx, context_pos = ctx_pos)

        full_out = model(
            tokens,
            context = ctx,
            context_pos = ctx_pos,
            self_attn_q_deltas = sa_q,
            self_attn_k_deltas = sa_k,
            cross_attn_q_deltas = ca_q,
            cross_attn_k_deltas = ca_k
        )

        # each delta parameter alters the output relative to omitting it

        assert not torch.allclose(full_out, baseline_out, atol = 1e-4)
        assert not torch.allclose(full_out, model(tokens, context = ctx, context_pos = ctx_pos, self_attn_k_deltas = sa_k, cross_attn_q_deltas = ca_q, cross_attn_k_deltas = ca_k), atol = 1e-4)
        assert not torch.allclose(full_out, model(tokens, context = ctx, context_pos = ctx_pos, self_attn_q_deltas = sa_q, cross_attn_q_deltas = ca_q, cross_attn_k_deltas = ca_k), atol = 1e-4)
        assert not torch.allclose(full_out, model(tokens, context = ctx, context_pos = ctx_pos, self_attn_q_deltas = sa_q, self_attn_k_deltas = sa_k, cross_attn_k_deltas = ca_k), atol = 1e-4)
        assert not torch.allclose(full_out, model(tokens, context = ctx, context_pos = ctx_pos, self_attn_q_deltas = sa_q, self_attn_k_deltas = sa_k, cross_attn_q_deltas = ca_q), atol = 1e-4)

        _, cache = model(
            tokens[:, :-1],
            context = ctx,
            context_pos = ctx_pos,
            self_attn_q_deltas = sa_q[:, :, :-1],
            self_attn_k_deltas = (sa_k[0][:, :-1], None),
            cross_attn_q_deltas = ca_q[:, :, :-1],
            cross_attn_k_deltas = ca_k,
            return_intermediates = True
        )

        cached_out = model(
            tokens,
            context = ctx,
            context_pos = ctx_pos,
            cache = cache,
            self_attn_q_deltas = sa_q,
            self_attn_k_deltas = sa_k,
            cross_attn_q_deltas = ca_q,
            cross_attn_k_deltas = ca_k
        )

        # cross_attn_k_deltas persists in the KV cache even when omitted on the cached decode step

        cached_omitting_ca_k = model(
            tokens,
            context = ctx,
            context_pos = ctx_pos,
            cache = cache,
            self_attn_q_deltas = sa_q,
            self_attn_k_deltas = sa_k,
            cross_attn_q_deltas = ca_q
        )

        _, cache_without_ca_k = model(
            tokens[:, :-1],
            context = ctx,
            context_pos = ctx_pos,
            self_attn_q_deltas = sa_q[:, :, :-1],
            self_attn_k_deltas = (sa_k[0][:, :-1], None),
            cross_attn_q_deltas = ca_q[:, :, :-1],
            return_intermediates = True
        )

        cached_without_ca_k = model(
            tokens,
            context = ctx,
            context_pos = ctx_pos,
            cache = cache_without_ca_k,
            self_attn_q_deltas = sa_q,
            self_attn_k_deltas = sa_k,
            cross_attn_q_deltas = ca_q
        )

    assert torch.allclose(full_out[:, -1:], cached_out[:, -1:], atol = 1e-5)
    assert torch.allclose(full_out[:, -1:], cached_omitting_ca_k[:, -1:], atol = 1e-5)
    assert not torch.allclose(cached_omitting_ca_k[:, -1:], cached_without_ca_k[:, -1:], atol = 1e-4)

    # descending cross_attn_dim_head tuple with only_cross and rotary_pos_emb

    desc_attn = AttentionLayers(
        dim = 64,
        depth = 2,
        heads = 4,
        cross_attn_dim_head = (32, 8),
        cross_attend = True,
        only_cross = True,
        rotary_pos_emb = True
    )
    desc_out = desc_attn(
        torch.randn(2, 6, 64),
        context = torch.randn(2, 8, 64),
        context_pos = torch.arange(8),
        cross_attn_q_deltas = (torch.randn(2, 6, 4 * 32), torch.randn(2, 6, 4 * 8)),
        cross_attn_k_deltas = (torch.randn(2, 8, 4 * 32), torch.randn(2, 8, 4 * 8))
    )
    assert desc_out.shape == (2, 6, 64)

    # validation errors for missing cross-attn layers or mismatched tuple length

    enc = Encoder(dim = 32, depth = 2, heads = 4)
    x_enc = torch.randn(2, 10, 32)
    with pytest.raises(AssertionError):
        enc(x_enc, cross_attn_q_deltas = torch.randn(2, 10, 4 * 64))

    with pytest.raises(AssertionError):
        enc(x_enc, self_attn_q_deltas = (torch.randn(2, 10, 4 * 64),))
