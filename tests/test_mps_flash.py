import pytest
param = pytest.mark.parametrize

import torch
from einops import rearrange
from torch_einops_utils.shape import shape

from x_transformers import Attend, CrossAttender, Decoder, Encoder, TransformerWrapper
from x_transformers.attend import exists
from x_transformers.attend.lucid import lucid_precondition_torch
from x_transformers.attend.mps_flash import (
    is_mps_flash_available,
    mps_flash_attention,
    mps_lucid_attention,
    mps_lucid_decode,
    mps_lucid_precondition
)

pytestmark = pytest.mark.skipif(
    not is_mps_flash_available(),
    reason = 'MPS with torch.mps.compile_shader not available'
)

DTYPE_TOLS = {
    torch.float32:  1e-4,
    torch.float16:  5e-3,
    torch.bfloat16: 5e-2,
}

def make_qkv(batch, heads, kv_heads, seq_len, dim_qk, dim_v = None, dtype = torch.float32):
    dim_v = dim_qk if not exists(dim_v) else dim_v
    q = torch.randn(batch, heads, seq_len, dim_qk, device = 'mps', dtype = dtype, requires_grad = True)
    k = torch.randn(batch, kv_heads, seq_len, dim_qk, device = 'mps', dtype = dtype, requires_grad = True)
    v = torch.randn(batch, kv_heads, seq_len, dim_v, device = 'mps', dtype = dtype, requires_grad = True)
    return q, k, v

def clone_for_grad(*tensors):
    return tuple(t.detach().clone().requires_grad_(True) for t in tensors)

def assert_grads_close(actual, expected, atol, rtol = 0.):
    for a, b in zip(actual, expected):
        assert torch.isfinite(a).all()
        assert torch.allclose(a.float(), b.float(), atol = atol, rtol = rtol)

# flash attention 2-4 e2e forward & backward

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('causal', (False, True))
@param('dim_head', (64, 128))
@param('kv_heads', (2, 4))
def test_mps_flash_attention(dtype, causal, dim_head, kv_heads):
    torch.manual_seed(0)

    q, k, v = make_qkv(2, 4, kv_heads, 137, dim_head, dtype = dtype)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    out, _ = Attend(causal = causal, flash = True)(q, k, v)
    out.backward(grad_out)

    ref, _ = Attend(causal = causal, flash = False)(q_ref, k_ref, v_ref)
    ref.backward(grad_out)
    torch.mps.synchronize()

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        DTYPE_TOLS[dtype]
    )

@param('dim_qk,dim_v', ((128, 64), (66, 66), (256, 256)))
def test_mps_flash_head_dims(dim_qk, dim_v):
    torch.manual_seed(1)

    q, k, v = make_qkv(2, 4, 2, 96, dim_qk, dim_v, dtype = torch.float16)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn(2, 4, 96, dim_v, device = 'mps', dtype = torch.float16)

    out, _ = Attend(causal = True, flash = True)(q, k, v)
    out.backward(grad_out)

    ref, _ = Attend(causal = True, flash = False)(q_ref, k_ref, v_ref)
    ref.backward(grad_out)
    torch.mps.synchronize()

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        DTYPE_TOLS[torch.float16]
    )

@param('softclamp', (False, True))
@param('sink_mode', ('none', '1d', '3d'))
@param('use_mask', (False, True))
def test_mps_flash_fused_features(softclamp, sink_mode, use_mask):
    torch.manual_seed(2)

    q, k, v = make_qkv(2, 4, 2, 96, 64)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    mask = None
    if use_mask:
        mask = torch.ones(2, 96, device = 'mps', dtype = torch.bool)
        mask[0, 50:] = False
        mask[1, :] = False

    sink = torch.randn(2, 4, 96, device = 'mps', requires_grad = True) if sink_mode == '3d' else None
    sink_ref = sink.detach().clone().requires_grad_(True) if exists(sink) else None

    attend_kwargs = dict(
        heads = 4,
        causal = True,
        head_learned_sink = (sink_mode == '1d'),
        softclamp_logits = softclamp,
        logit_softclamp_value = 20.,
    )

    flash_attend = Attend(flash_fn = mps_flash_attention, **attend_kwargs).to('mps')
    eager_attend = Attend(flash = False, **attend_kwargs).to('mps')

    if sink_mode == '1d':
        with torch.no_grad():
            flash_attend.head_attn_sink.normal_()
            eager_attend.head_attn_sink.copy_(flash_attend.head_attn_sink)

    out, _ = flash_attend(q, k, v, mask = mask, sink_logits = sink)
    out.backward(grad_out)

    ref, _ = eager_attend(q_ref, k_ref, v_ref, mask = mask, sink_logits = sink_ref)
    ref.backward(grad_out)
    torch.mps.synchronize()

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        1e-4
    )

    if sink_mode == '1d':
        assert_grads_close((flash_attend.head_attn_sink.grad,), (eager_attend.head_attn_sink.grad,), 1e-4)
    elif sink_mode == '3d':
        assert_grads_close((sink.grad,), (sink_ref.grad,), 1e-4)

def test_mps_flash_sliding_window():
    torch.manual_seed(3)

    q, k, v = make_qkv(2, 4, 4, 128, 64)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    out = mps_flash_attention(q, k, v, causal = True, window_size = 32)
    out.backward(grad_out)

    pos = torch.arange(128, device = 'mps')
    window_mask = (pos[None, :] <= pos[:, None]) & (pos[None, :] >= pos[:, None] - 31)
    ref, _ = Attend(causal = False, flash = False)(q_ref, k_ref, v_ref, mask = rearrange(window_mask, 'i j -> 1 1 i j'))
    ref.backward(grad_out)
    torch.mps.synchronize()

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        1e-4
    )

# full 2D / 3D / 4D attn_mask & cross-attention e2e forward & backward

@param('mask_kind', ('2d', '3d_batch', '3d_heads', '4d_shared', '4d_full'))
@param('causal', (False, True))
@param('dim_head', (64, 128))
def test_mps_flash_full_attn_mask(mask_kind, causal, dim_head):
    torch.manual_seed(9)

    batch, heads, kv_heads, seq_len = 2, 4, 2, 73
    q, k, v = make_qkv(batch, heads, kv_heads, seq_len, dim_head)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    specs = {
        '2d':        ((seq_len, seq_len),               (17, slice(None)),       'i j -> 1 1 i j'),
        '3d_batch':  ((batch, seq_len, seq_len),        (0, 11, slice(None)),    'b i j -> b 1 i j'),
        '3d_heads':  ((heads, seq_len, seq_len),        (2, 19, slice(None)),    'h i j -> 1 h i j'),
        '4d_shared': ((batch, 1, seq_len, seq_len),     (1, 0, 23, slice(None)), None),
        '4d_full':   ((batch, heads, seq_len, seq_len), (0, 1, 29, slice(None)), None),
    }
    mask_shape, dead_idx, ref_pat = specs[mask_kind]
    attn_mask = torch.rand(*mask_shape, device = 'mps') > 0.35
    attn_mask[dead_idx] = False

    if causal:
        eye = torch.eye(seq_len, device = 'mps', dtype = torch.bool).view(*((1,) * (attn_mask.ndim - 2)), seq_len, seq_len)
        attn_mask = attn_mask | (eye & attn_mask.any(dim = -1, keepdim = True))

    ref_mask = rearrange(attn_mask, ref_pat) if exists(ref_pat) else attn_mask

    out = mps_flash_attention(q, k, v, causal = causal, attn_mask = attn_mask, gqa_mod_layout = True)
    out.backward(grad_out)

    ref, _ = Attend(causal = causal, flash = False)(q_ref, k_ref, v_ref, mask = ref_mask)
    ref.backward(grad_out)
    torch.mps.synchronize()

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        1e-4
    )

@param('q_len,k_len', ((37, 83), (65, 29)))
@param('mask_mode', ('none', 'key_mask', 'full_mask', 'both'))
def test_mps_flash_cross_attention(q_len, k_len, mask_mode):
    torch.manual_seed(10)

    batch, heads, kv_heads, dim_qk, dim_v = 2, 4, 2, 64, 48
    q = torch.randn(batch, heads, q_len, dim_qk, device = 'mps', requires_grad = True)
    k = torch.randn(batch, kv_heads, k_len, dim_qk, device = 'mps', requires_grad = True)
    v = torch.randn(batch, kv_heads, k_len, dim_v, device = 'mps', requires_grad = True)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn(batch, heads, q_len, dim_v, device = 'mps')

    key_mask = None
    attn_mask = None
    if mask_mode in ('key_mask', 'both'):
        key_mask = torch.ones(batch, k_len, device = 'mps', dtype = torch.bool)
        key_mask[0, k_len // 2:] = False
    if mask_mode in ('full_mask', 'both'):
        attn_mask = torch.rand(batch, heads, q_len, k_len, device = 'mps') > 0.35
        attn_mask[1, 2, 5, :] = False

    ref_mask = None
    if exists(key_mask):
        ref_mask = rearrange(key_mask, 'b j -> b 1 1 j')
    if exists(attn_mask):
        ref_mask = (ref_mask & attn_mask) if exists(ref_mask) else attn_mask

    out = mps_flash_attention(q, k, v, causal = False, key_mask = key_mask, attn_mask = attn_mask, gqa_mod_layout = True)
    out.backward(grad_out)

    ref, _ = Attend(causal = False, flash = False)(q_ref, k_ref, v_ref, mask = ref_mask)
    ref.backward(grad_out)
    torch.mps.synchronize()

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        1e-4
    )

@param('per_head', (False, True))
@param('q_len,k_len,causal', ((53, 53, False), (53, 53, True), (37, 61, False)))
def test_mps_flash_talking_heads_full_mask(per_head, q_len, k_len, causal):
    torch.manual_seed(11)

    batch, heads, kv_heads, dim_head = 2, 4, 2, 64
    q = torch.randn(batch, heads, q_len, dim_head, device = 'mps', requires_grad = True)
    k = torch.randn(batch, kv_heads, k_len, dim_head, device = 'mps', requires_grad = True)
    v = torch.randn(batch, kv_heads, k_len, dim_head, device = 'mps', requires_grad = True)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    mh = heads if per_head else 1
    mask = torch.rand(batch, mh, q_len, k_len, device = 'mps') > 0.35
    mask[0, :, 7, :] = False
    if causal:
        eye = torch.eye(q_len, device = 'mps', dtype = torch.bool)[None, None]
        mask = mask | (eye & mask.any(dim = -1, keepdim = True))

    attend_kwargs = dict(
        heads = heads,
        causal = causal,
        pre_talking_heads = True,
        post_talking_heads = True,
        pre_scale_post_talking_heads = True
    )
    flash_attend = Attend(flash = True, **attend_kwargs).to('mps')
    eager_attend = Attend(flash = False, **attend_kwargs).to('mps')

    with torch.no_grad():
        for p_flash, p_eager in zip(flash_attend.parameters(), eager_attend.parameters()):
            p_flash.normal_(0., 0.3)
            p_eager.copy_(p_flash)

    out, _ = flash_attend(q, k, v, mask = mask)
    out.backward(grad_out)

    ref, _ = eager_attend(q_ref, k_ref, v_ref, mask = mask)
    ref.backward(grad_out)
    torch.mps.synchronize()

    assert_grads_close(
        (out, q.grad, k.grad, v.grad, *(p.grad for p in flash_attend.parameters())),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad, *(p.grad for p in eager_attend.parameters())),
        atol = 2e-4,
        rtol = 1e-4
    )

@param('mode', ('encoder', 'decoder', 'cross'))
def test_mps_flash_e2e_self_cross_and_masks(mode):
    torch.manual_seed(12)

    dim, heads, kv_heads = 128, 4, 2
    layer_kwargs = dict(dim = dim, depth = 2, heads = heads, attn_kv_heads = kv_heads, rotary_pos_emb = (mode != 'cross'))

    if mode == 'encoder':
        flash_net = Encoder(attn_flash = True, **layer_kwargs).to('mps')
        eager_net = Encoder(attn_flash = False, **layer_kwargs).to('mps')
        x = torch.randn(2, 48, dim, device = 'mps')
        mask = torch.ones(2, 48, device = 'mps', dtype = torch.bool)
        mask[0, 36:] = False
        attn_mask = torch.rand(2, heads, 48, 48, device = 'mps') > 0.3
        attn_mask[1, 0, 5, :] = False
        call_kwargs = dict(mask = mask, attn_mask = attn_mask)
    elif mode == 'decoder':
        flash_net = Decoder(attn_flash = True, attn_max_attend_past = 24, **layer_kwargs).to('mps')
        eager_net = Decoder(attn_flash = False, attn_max_attend_past = 24, **layer_kwargs).to('mps')
        x = torch.randn(2, 48, dim, device = 'mps')
        mask = torch.ones(2, 48, device = 'mps', dtype = torch.bool)
        mask[0, 40:] = False
        attn_mask = torch.ones(48, 48, device = 'mps', dtype = torch.bool)
        attn_mask[24:, :24] = False
        call_kwargs = dict(mask = mask, attn_mask = attn_mask)
    else:
        flash_net = CrossAttender(attn_flash = True, **layer_kwargs).to('mps')
        eager_net = CrossAttender(attn_flash = False, **layer_kwargs).to('mps')
        x = torch.randn(2, 37, dim, device = 'mps')
        context = torch.randn(2, 61, dim, device = 'mps')
        context_mask = torch.ones(2, 61, device = 'mps', dtype = torch.bool)
        context_mask[0, 45:] = False
        attn_mask = torch.rand(37, 61, device = 'mps') > 0.3
        call_kwargs = dict(context = context, context_mask = context_mask, attn_mask = attn_mask)

    eager_net.load_state_dict(flash_net.state_dict())
    grad_out = torch.randn_like(x)

    x_flash = x.clone().requires_grad_(True)
    x_eager = x.clone().requires_grad_(True)

    out_flash = flash_net(x_flash, **call_kwargs)
    out_flash.backward(grad_out)

    out_eager = eager_net(x_eager, **call_kwargs)
    out_eager.backward(grad_out)
    torch.mps.synchronize()

    assert (out_flash - out_eager).abs().max().item() < 5e-4
    assert (x_flash.grad - x_eager.grad).abs().max().item() < 5e-4

    for (name, p_f), (_, p_e) in zip(flash_net.named_parameters(), eager_net.named_parameters()):
        assert exists(p_f.grad) and exists(p_e.grad), f'missing grad for {name}'
        assert (p_f.grad - p_e.grad).abs().max().item() < 1e-3, f'grad mismatch for {name}'

# fused talking heads (pre, post, pre_scale_post) e2e forward & backward

@param('pre,post,pre_scale_post', (
    (True, False, False),
    (False, True, False),
    (False, False, True),
    (True, True, False),
    (True, True, True),
))
@param('causal', (False, True))
@param('kv_heads', (2, 4))
@param('dtype', (torch.float32, torch.float16))
def test_mps_flash_talking_heads(pre, post, pre_scale_post, causal, kv_heads, dtype):
    torch.manual_seed(7)

    q, k, v = make_qkv(2, 4, kv_heads, 65, 64, dtype = dtype)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    mask = torch.ones(2, 65, device = 'mps', dtype = torch.bool)
    mask[0, 40:] = False

    attend_kwargs = dict(
        heads = 4,
        causal = causal,
        pre_talking_heads = pre,
        post_talking_heads = post,
        pre_scale_post_talking_heads = pre_scale_post
    )

    flash_attend = Attend(flash = True, **attend_kwargs).to(device = 'mps', dtype = dtype)
    eager_attend = Attend(flash = False, **attend_kwargs).to(device = 'mps', dtype = dtype)

    with torch.no_grad():
        for p_flash, p_eager in zip(flash_attend.parameters(), eager_attend.parameters()):
            p_flash.normal_(0., 0.3)
            p_eager.copy_(p_flash)

    out, _ = flash_attend(q, k, v, mask = mask)
    out.backward(grad_out)

    ref, _ = eager_attend(q_ref, k_ref, v_ref, mask = mask)
    ref.backward(grad_out)
    torch.mps.synchronize()

    atol, rtol = (2e-4, 1e-4) if dtype == torch.float32 else (5e-2, 1e-2)
    assert_grads_close(
        (out, q.grad, k.grad, v.grad, *(p.grad for p in flash_attend.parameters())),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad, *(p.grad for p in eager_attend.parameters())),
        atol = atol,
        rtol = rtol
    )

# fused metal lucid attention & single-pass decode

@param('use_beta', (False, True))
@param('chunk_size', (None, 32, 20))
@param('use_mask', (False, True))
@param('dtype', (torch.float32, torch.float16))
def test_mps_lucid_attention(use_beta, chunk_size, use_mask, dtype):
    torch.manual_seed(4)

    q, k, v = make_qkv(2, 8, 2, 97, 64, dtype = dtype)
    beta = (2. * torch.randn(2, 2, 97, device = 'mps', dtype = dtype).sigmoid()).detach().requires_grad_(True) if use_beta else None

    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    beta_ref = beta.detach().clone().requires_grad_(True) if use_beta else None
    grad_out = torch.randn_like(q)

    key_mask = None
    if use_mask:
        key_mask = torch.ones(2, 97, device = 'mps', dtype = torch.bool)
        key_mask[0, 50:] = False
        key_mask[1, :] = False

    out = mps_lucid_attention(q, k, v, beta = beta, chunk_size = chunk_size, key_mask = key_mask, gqa_mod_layout = True)
    out.backward(grad_out)

    precond_ref = lucid_precondition_torch(k_ref, v_ref, beta = beta_ref, scale = 64 ** -0.5, chunk_size = chunk_size, key_mask = key_mask)
    ref, _ = Attend(causal = True, flash = False)(q_ref, k_ref, precond_ref, mask = key_mask)
    ref.backward(grad_out)
    torch.mps.synchronize()

    tol = 5e-4 if dtype == torch.float32 else 2e-2
    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        tol
    )

    if use_beta:
        assert_grads_close((beta.grad,), (beta_ref.grad,), tol, rtol = 1e-2 if dtype != torch.float32 else 0.)

@param('use_beta', (False, True))
@param('chunk_size', (None, 32))
@param('gqa_mod_layout', (False, True))
def test_mps_lucid_decode(use_beta, chunk_size, gqa_mod_layout):
    torch.manual_seed(5)

    q = torch.randn(2, 8, 48, 64, device = 'mps')
    k = torch.randn(2, 2, 48, 64, device = 'mps')
    v = torch.randn(2, 2, 48, 64, device = 'mps')
    beta = 2. * torch.randn(2, 2, 48, device = 'mps').sigmoid() if use_beta else None

    with torch.no_grad():
        out_full = mps_lucid_attention(q, k, v, beta = beta, chunk_size = chunk_size, gqa_mod_layout = gqa_mod_layout)

        k_cache = k[:, :, :30]
        y_cache = mps_lucid_precondition(k_cache, v[:, :, :30], beta = beta[:, :, :30] if use_beta else None, chunk_size = chunk_size)
        outputs = [mps_flash_attention(q[:, :, :30], k_cache, y_cache, causal = True, gqa_mod_layout = gqa_mod_layout)]

        for t in range(30, 48):
            out_step, y_step = mps_lucid_decode(
                q[:, :, t : t + 1],
                k[:, :, t : t + 1],
                v[:, :, t : t + 1],
                k_cache,
                y_cache,
                beta_new = beta[:, :, t : t + 1] if use_beta else None,
                chunk_size = chunk_size,
                gqa_mod_layout = gqa_mod_layout
            )
            k_cache = torch.cat((k_cache, k[:, :, t : t + 1]), dim = -2)
            y_cache = torch.cat((y_cache, y_step), dim = -2)
            outputs.append(out_step)

        assert (out_full - torch.cat(outputs, dim = -2)).abs().max().item() < 1e-4

# talking heads + LUCID e2e transformer: regular mps vs flash mps

@param('pre,post,pre_scale_post', (
    (True, True, False),
    (True, True, True),
))
@param('chunk_size', (None, 32))
def test_mps_talking_heads_lucid_e2e_equivalence(pre, post, pre_scale_post, chunk_size):
    torch.manual_seed(8)

    decoder_kwargs = dict(
        dim = 128,
        depth = 2,
        heads = 4,
        attn_kv_heads = 2,
        rotary_pos_emb = True,
        attn_lucid = True,
        attn_lucid_beta = True,
        attn_lucid_chunk_size = chunk_size,
        attn_pre_talking_heads = pre,
        attn_post_talking_heads = post,
        attn_pre_scale_post_talking_heads = pre_scale_post,
        verbose = False
    )

    flash_model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 128,
        attn_layers = Decoder(attn_flash = True, **decoder_kwargs)
    ).to('mps')

    eager_model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 128,
        attn_layers = Decoder(attn_flash = False, **decoder_kwargs)
    ).to('mps')

    with torch.no_grad():
        for name, param in flash_model.named_parameters():
            if 'talking_heads' in name or 'to_lucid_beta' in name:
                param.normal_(0., 0.3)
        eager_model.load_state_dict(flash_model.state_dict())

    tokens = torch.randint(0, 128, (2, 48), device = 'mps')
    grad_out = torch.randn(2, 48, 128, device = 'mps')

    flash_logits = flash_model(tokens)
    flash_logits.backward(grad_out)

    eager_logits = eager_model(tokens)
    eager_logits.backward(grad_out)
    torch.mps.synchronize()

    assert (flash_logits - eager_logits).abs().max().item() < 5e-4

    for (name, p_flash), (_, p_eager) in zip(flash_model.named_parameters(), eager_model.named_parameters()):
        assert exists(p_flash.grad) and exists(p_eager.grad), f'missing grad for {name}'
        assert (p_flash.grad - p_eager.grad).abs().max().item() < 1e-3, f'grad mismatch for {name}'

    # cached decode equivalence on flash mps

    flash_model.eval()
    eager_model.eval()

    with torch.no_grad():
        full_eager = eager_model(tokens)
        prefix, cache = flash_model(tokens[:, :30], return_intermediates = True)
        steps = [prefix]

        for t in range(30, 48):
            step_logits, cache = flash_model(tokens[:, :t + 1], cache = cache, return_intermediates = True)
            steps.append(step_logits[:, -1:])

        torch.mps.synchronize()
        assert (full_eager - torch.cat(steps, dim = 1)).abs().max().item() < 5e-4

# end-to-end transformer forward, backward, and cached decode on mps

@param('lucid', (False, True))
@param('polar_pos_emb', (False, True))
def test_mps_flash_e2e_transformer(lucid, polar_pos_emb):
    torch.manual_seed(6)

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = 256,
        attn_layers = Decoder(
            dim = 256,
            depth = 2,
            heads = 4,
            attn_kv_heads = 2,
            attn_flash = True,
            attn_lucid = lucid,
            attn_lucid_beta = lucid,
            rotary_pos_emb = not polar_pos_emb,
            polar_pos_emb = polar_pos_emb
        )
    ).to(device = 'mps', dtype = torch.float16)

    tokens = torch.randint(0, 256, (2, 128), device = 'mps')
    logits = model(tokens)
    logits.float().mean().backward()
    torch.mps.synchronize()

    shape(logits, 'b n d', b = 2, n = 128, d = 256)
    assert torch.isfinite(logits).all()
    assert all(exists(p.grad) and torch.isfinite(p.grad).all() for p in model.parameters())

    model.eval()
    with torch.no_grad():
        _, cache = model(tokens[:, :16], return_intermediates = True)
        step_logits, _ = model(tokens[:, :17], cache = cache, return_intermediates = True)
        torch.mps.synchronize()
        assert torch.isfinite(step_logits).all()

# regressions

def test_mps_flash_unaligned_fp16_slice():
    torch.manual_seed(20)
    buf = torch.randn(2 * 4 * 32 * 64 + 1, device = 'mps', dtype = torch.float16)
    q = buf[1:].view(2, 4, 32, 64)
    k = torch.randn(2, 4, 32, 64, device = 'mps', dtype = torch.float16)
    v = torch.randn(2, 4, 32, 64, device = 'mps', dtype = torch.float16)

    out = mps_flash_attention(q, k, v, causal = True)
    ref, _ = Attend(causal = True, flash = False)(q, k, v)
    torch.mps.synchronize()
    assert torch.allclose(out.float(), ref.float(), atol = 5e-3)

def test_mps_flash_ambiguous_3d_mask_and_causal_dead_row():
    torch.manual_seed(21)
    q = torch.randn(4, 4, 16, 32, device = 'mps')
    with pytest.raises(AssertionError):
        mps_flash_attention(q, q, q, attn_mask = torch.ones(4, 16, 16, device = 'mps', dtype = torch.bool))

    q2 = torch.randn(1, 2, 16, 32, device = 'mps')
    mask = torch.ones(1, 2, 16, 16, device = 'mps', dtype = torch.bool)
    mask[0, 0, 5, :6] = False
    fa = Attend(heads = 2, causal = True, flash = True, post_talking_heads = True).to('mps')
    with torch.no_grad():
        fa.post_softmax_talking_heads.weight.fill_(0.5)
        out, _ = fa(q2, q2, q2, mask = mask)
        torch.mps.synchronize()
        assert out[0, 0, 5].abs().max().item() == 0.

def test_mps_lucid_pope_dim_mismatch_and_deltanet_beta():
    from x_transformers.attend.lucid import LucidAttend, LucidPreconditioner

    torch.manual_seed(22)
    # deltanet beta self-regulation
    k_same = torch.randn(1, 1, 1, 64, device = 'mps').expand(1, 1, 4, 64).clone()
    v_same = torch.randn(1, 1, 1, 64, device = 'mps').expand(1, 1, 4, 64).clone()
    beta_same = torch.tensor([[[1.0, 0.5, 1.5, 0.0]]], device = 'mps')
    y_same = mps_lucid_precondition(k_same, v_same, beta = beta_same)
    torch.mps.synchronize()
    assert (y_same.cumsum(dim = -2) - v_same).abs().max().item() < 1e-4

    # dim_k != dim_v lucid fwd/bwd
    k = torch.randn(2, 2, 65, 128, device = 'mps', requires_grad = True)
    v = torch.randn(2, 2, 65, 64, device = 'mps', requires_grad = True)
    beta = (2. * torch.randn(2, 2, 65, device = 'mps').sigmoid()).detach().requires_grad_(True)
    kr, vr, br = clone_for_grad(k, v, beta)
    go = torch.randn_like(v)

    ym = mps_lucid_precondition(k, v, beta = beta, chunk_size = 24)
    ym.backward(go)
    yr = lucid_precondition_torch(kr, vr, beta = br, scale = 128 ** -0.5, chunk_size = 24)
    yr.backward(go)
    torch.mps.synchronize()
    assert_grads_close((ym, k.grad, v.grad, beta.grad), (yr, kr.grad, vr.grad, br.grad), 5e-4)

    # custom preconditioner scale decode
    prec = LucidPreconditioner(scale = 0.25)
    att = LucidAttend(causal = True, preconditioner = prec, flash = True).to('mps')
    qd = torch.randn(1, 4, 20, 64, device = 'mps')
    kd = torch.randn(1, 2, 20, 64, device = 'mps')
    vd = torch.randn(1, 2, 20, 64, device = 'mps')
    bd = 2. * torch.randn(1, 2, 20, device = 'mps').sigmoid()
    with torch.no_grad():
        full_o, _ = att(qd, kd, vd, beta = bd)
        _, inter = att(qd[:, :, :19], kd[:, :, :19], vd[:, :, :19], beta = bd[:, :, :19])
        step_o, _ = att(qd[:, :, 19:20], kd[:, :, 19:20], vd[:, :, 19:20], beta = bd[:, :, 19:20], cached_kv = (kd[:, :, :19], inter.values))
        torch.mps.synchronize()
        assert (full_o[:, :, 19:20] - step_o).abs().max().item() < 1e-4

    # 4d mask lucid prefix isolation
    dec = Decoder(dim = 64, depth = 1, heads = 4, attn_kv_heads = 2, attn_lucid = True, attn_lucid_beta = True, attn_max_attend_past = 8).to('mps')
    x1 = torch.randn(2, 20, 64, device = 'mps')
    x2 = x1.clone()
    x2[:, :5] = torch.randn(2, 5, 64, device = 'mps')
    mask = torch.ones(2, 20, device = 'mps', dtype = torch.bool)
    mask[:, :5] = False
    with torch.no_grad():
        assert (dec(x1, mask = mask)[:, 15:] - dec(x2, mask = mask)[:, 15:]).abs().max().item() < 1e-6

# fused positional embeddings (rotary, pope, inkling rel-proj)

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('rot_dim', (32, 64))
@param('use_xpos', (False, True))
@param('prefix_kv', (0, 4))
def test_mps_flash_fused_rotary(dtype, rot_dim, use_xpos, prefix_kv):
    from x_transformers.x_transformers import RotaryEmbedding, apply_rotary_to_qk

    torch.manual_seed(23)
    seq_len, dim_head = 101, 64

    q = torch.randn(2, 4, seq_len, dim_head, device = 'mps', dtype = dtype, requires_grad = True)
    k = torch.randn(2, 2, seq_len + prefix_kv, dim_head, device = 'mps', dtype = dtype, requires_grad = True)
    v = torch.randn(2, 2, seq_len + prefix_kv, 48, device = 'mps', dtype = dtype, requires_grad = True)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    go = torch.randn(2, 4, seq_len, 48, device = 'mps', dtype = dtype)

    rope = RotaryEmbedding(rot_dim, use_xpos = use_xpos).to('mps')
    rotary_emb = rope(torch.arange(seq_len, device = 'mps'))

    out = mps_flash_attention(
        q, k, v,
        causal = True,
        gqa_mod_layout = True,
        rotary_pos_emb = rotary_emb,
        pos_emb_prefix_kv = prefix_kv
    )
    out.backward(go)

    qr_rot, kr_rot = apply_rotary_to_qk(q_ref, k_ref, rotary_emb, prefix_kv = prefix_kv)
    ref, _ = Attend(causal = True, flash = False, scale = dim_head ** -0.5)(qr_rot, kr_rot, v_ref)
    ref.backward(go)
    torch.mps.synchronize()

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        DTYPE_TOLS[dtype] * 1.5
    )

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('dim_head', (37, 64, 128))
@param('use_bias', (False, True))
@param('prefix_kv', (0, 3))
def test_mps_flash_fused_pope(dtype, dim_head, use_bias, prefix_kv):
    from x_transformers.x_transformers import PolarEmbedding, apply_polar_to_qk

    torch.manual_seed(24)
    seq_len = 85

    q = torch.randn(2, 4, seq_len, dim_head, device = 'mps', dtype = dtype, requires_grad = True)
    k = torch.randn(2, 2, seq_len + prefix_kv, dim_head, device = 'mps', dtype = dtype, requires_grad = True)
    v = torch.randn(2, 2, seq_len + prefix_kv, 48, device = 'mps', dtype = dtype, requires_grad = True)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    go = torch.randn(2, 4, seq_len, 48, device = 'mps', dtype = dtype)

    pope_mod = PolarEmbedding(dim_head, heads = 4, bias_uniform_init = True).to('mps')
    freqs, bias_param = pope_mod(torch.arange(seq_len, device = 'mps'))
    bias = bias_param.detach().clone().requires_grad_(True) if use_bias else None
    bias_ref = bias.detach().clone().requires_grad_(True) if use_bias else None

    out = mps_flash_attention(
        q, k, v,
        causal = True,
        softclamp_value = 25.,
        gqa_mod_layout = True,
        polar_pos_emb = (freqs, bias),
        pos_emb_prefix_kv = prefix_kv
    )
    out.backward(go)

    qr_pope, kr_pope = apply_polar_to_qk(q_ref, k_ref, (freqs, bias_ref), prefix_kv = prefix_kv)
    ref, _ = Attend(causal = True, flash = False, scale = dim_head ** -0.5, softclamp_logits = True, logit_softclamp_value = 25.)(qr_pope, kr_pope, v_ref)
    ref.backward(go)
    torch.mps.synchronize()

    tol = DTYPE_TOLS[dtype] * 2.0
    rtol = 5e-2 if dtype != torch.float32 else 1e-4
    assert_grads_close((out, q.grad, k.grad, v.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad), tol, rtol = rtol)
    if use_bias:
        assert_grads_close((bias.grad,), (bias_ref.grad,), tol * 4., rtol = rtol)

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('prefix_kv', (0, 4))
@param('with_pope', (False, True))
def test_mps_flash_fused_rel_proj_inkling(dtype, prefix_kv, with_pope):
    from x_transformers.x_transformers import PolarEmbedding, RelativeProjPositionalBias, apply_polar_to_qk

    torch.manual_seed(25)
    seq_len, dim_head, num_basis, max_dist = 93, 64, 16, 48

    q = torch.randn(2, 4, seq_len, dim_head, device = 'mps', dtype = dtype, requires_grad = True)
    k = torch.randn(2, 2, seq_len + prefix_kv, dim_head, device = 'mps', dtype = dtype, requires_grad = True)
    v = torch.randn(2, 2, seq_len + prefix_kv, dim_head, device = 'mps', dtype = dtype, requires_grad = True)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    go = torch.randn_like(q)

    rel_mod = RelativeProjPositionalBias(dim = 64, heads = 4, num_distance_basis = num_basis, max_dist = max_dist).to('mps')
    x_in = torch.randn(2, seq_len, 64, device = 'mps')
    w = rel_mod.to_distance_weights(x_in).detach().to(dtype).requires_grad_(True)
    bank = rel_mod.distance_bank.detach().clone().to(dtype).requires_grad_(True)
    w_ref, bank_ref = clone_for_grad(w, bank)

    pope_emb = None
    bias_ref = None
    if with_pope:
        pope_mod = PolarEmbedding(dim_head, heads = 4, bias_uniform_init = True).to('mps')
        freqs, bias_p = pope_mod(torch.arange(seq_len, device = 'mps'))
        bias = bias_p.detach().clone().requires_grad_(True)
        bias_ref = bias.detach().clone().requires_grad_(True)
        pope_emb = (freqs, bias)

    out = mps_flash_attention(
        q, k, v,
        causal = True,
        gqa_mod_layout = True,
        polar_pos_emb = pope_emb,
        rel_proj_pos_bias = (w, bank),
        pos_emb_prefix_kv = prefix_kv
    )
    out.backward(go)

    pos_q = torch.arange(seq_len, device = 'mps')[:, None]
    pos_k = torch.arange(seq_len, device = 'mps')[None, :]
    rel_dist = pos_q - pos_k
    valid = (rel_dist >= 0) & (rel_dist < max_dist)
    curves = torch.einsum('b h n r, r d -> b h n d', w_ref.float(), bank_ref.float())
    bias_mat = curves.gather(-1, rel_dist.clamp(0, max_dist - 1).expand(2, 4, seq_len, seq_len)).masked_fill(~valid, 0.)
    if prefix_kv > 0:
        bias_mat = torch.nn.functional.pad(bias_mat, (prefix_kv, 0), value = 0.)

    qr_in, kr_in = apply_polar_to_qk(q_ref, k_ref, (freqs, bias_ref), prefix_kv = prefix_kv) if with_pope else (q_ref, k_ref)
    ref, _ = Attend(causal = True, flash = False, scale = dim_head ** -0.5)(qr_in, kr_in, v_ref, attn_bias = bias_mat.to(dtype))
    ref.backward(go)
    torch.mps.synchronize()

    tol = DTYPE_TOLS[dtype] * 2.0
    rtol = 5e-2 if dtype != torch.float32 else 1e-4
    assert_grads_close((out, q.grad, k.grad, v.grad, w.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad, w_ref.grad), tol, rtol = rtol)
    assert_grads_close((bank.grad,), (bank_ref.grad,), tol * 4., rtol = 1e-1 if dtype == torch.bfloat16 else rtol)
    if with_pope:
        assert_grads_close((pope_emb[1].grad,), (bias_ref.grad,), tol * 4., rtol = rtol)

@param('mode', ('rotary', 'pope', 'rel_proj', 'pope_rel_proj', 'lucid_rel_proj'))
@param('num_mem_kv', (0, 4))
def test_mps_flash_e2e_fused_pos_emb_equivalence(mode, num_mem_kv, monkeypatch):
    import x_transformers.x_transformers as xt

    if mode == 'lucid_rel_proj' and num_mem_kv > 0:
        pytest.skip('LUCID cached decode does not support num_mem_kv > 0')

    torch.manual_seed(26)
    decoder_kwargs = dict(
        dim = 128,
        depth = 2,
        heads = 4,
        attn_kv_heads = 2,
        attn_num_mem_kv = num_mem_kv,
        rotary_pos_emb = mode in ('rotary', 'lucid_rel_proj'),
        polar_pos_emb = mode in ('pope', 'pope_rel_proj'),
        attn_use_rel_proj_pos_bias = 'rel_proj' in mode,
        attn_rel_proj_max_dist = 48,
        attn_lucid = mode == 'lucid_rel_proj',
        attn_lucid_beta = mode == 'lucid_rel_proj',
        verbose = False
    )

    flash_model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 128,
        attn_layers = Decoder(attn_flash = True, **decoder_kwargs)
    ).to('mps')

    eager_model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 128,
        attn_layers = Decoder(attn_flash = False, **decoder_kwargs)
    ).to('mps')

    with torch.no_grad():
        for name, param in flash_model.named_parameters():
            if 'learned_bias' in name or 'distance_bank' in name:
                param.uniform_(-1.0, 0.0)
        eager_model.load_state_dict(flash_model.state_dict())

    tokens = torch.randint(0, 128, (2, 48), device = 'mps')
    grad_out = torch.randn(2, 48, 128, device = 'mps')

    # prove flash_model actually fuses instead of calling eager pos-emb ops
    with monkeypatch.context() as mp:
        def forbid(name):
            def _boom(*args, **kwargs):
                raise AssertionError(f'{name} should have been fused into mps_flash_attention')
            return _boom

        if mode == 'rotary':
            mp.setattr(xt, 'apply_rotary_pos_emb', forbid('apply_rotary_pos_emb'))
        if 'pope' in mode:
            mp.setattr(xt, 'apply_polar_pos_emb', forbid('apply_polar_pos_emb'))
        if 'rel_proj' in mode:
            mp.setattr(xt.RelativeProjPositionalBias, 'forward', forbid('RelativeProjPositionalBias.forward'))

        flash_logits = flash_model(tokens)
        flash_logits.backward(grad_out)

    eager_logits = eager_model(tokens)
    eager_logits.backward(grad_out)
    torch.mps.synchronize()

    assert (flash_logits - eager_logits).abs().max().item() < 5e-4
    for (name, p_flash), (_, p_eager) in zip(flash_model.named_parameters(), eager_model.named_parameters()):
        assert exists(p_flash.grad) and exists(p_eager.grad), f'missing grad for {name}'
        assert torch.allclose(p_flash.grad, p_eager.grad, atol = 2e-3, rtol = 5e-3), f'grad mismatch for {name}'

    # cached autoregressive decode equivalence
    flash_model.eval()
    eager_model.eval()
    with torch.no_grad():
        full_eager = eager_model(tokens)
        prefix, cache = flash_model(tokens[:, :30], return_intermediates = True)
        steps = [prefix]
        for t in range(30, 48):
            step_logits, cache = flash_model(tokens[:, :t + 1], cache = cache, return_intermediates = True)
            steps.append(step_logits[:, -1:])
        torch.mps.synchronize()
        assert (full_eager - torch.cat(steps, dim = 1)).abs().max().item() < 5e-4

def test_mps_flash_pos_emb_compat_amp_mqa_zero_kv_cross_and_cpu():
    torch.manual_seed(27)
    tokens = torch.randint(0, 64, (2, 32), device = 'mps')

    # AMP autocast fp16 with PoPE + Inkling
    amp_model = TransformerWrapper(
        num_tokens = 64, max_seq_len = 64,
        attn_layers = Decoder(dim = 128, depth = 1, heads = 4, attn_kv_heads = 2, attn_flash = True, polar_pos_emb = True, attn_use_rel_proj_pos_bias = True)
    ).to('mps')
    with torch.autocast('mps', dtype = torch.float16):
        amp_model(tokens).float().mean().backward()
    assert all(exists(p.grad) and torch.isfinite(p.grad).all() for p in amp_model.parameters())

    # MQA (attn_one_kv_head = True) with PoPE + Inkling
    mqa_kw = dict(dim = 128, depth = 1, heads = 4, attn_one_kv_head = True, polar_pos_emb = True, attn_use_rel_proj_pos_bias = True, verbose = False)
    mqa_f = TransformerWrapper(num_tokens = 64, max_seq_len = 64, attn_layers = Decoder(attn_flash = True, **mqa_kw)).to('mps')
    mqa_e = TransformerWrapper(num_tokens = 64, max_seq_len = 64, attn_layers = Decoder(attn_flash = False, **mqa_kw)).to('mps')
    mqa_e.load_state_dict(mqa_f.state_dict())
    go = torch.randn(2, 32, 64, device = 'mps')
    of, oe = mqa_f(tokens), mqa_e(tokens)
    of.backward(go); oe.backward(go)
    torch.mps.synchronize()
    assert (of - oe).abs().max().item() < 5e-4

    # add_zero_kv with Rotary + Inkling (fused) and with PoPE (seamless fallback)
    for use_pope in (False, True):
        zkv_kw = dict(
            dim = 128, depth = 1, heads = 4, attn_add_zero_kv = True,
            rotary_pos_emb = not use_pope, polar_pos_emb = use_pope,
            attn_use_rel_proj_pos_bias = True, verbose = False
        )
        zf = TransformerWrapper(num_tokens = 64, max_seq_len = 64, attn_layers = Decoder(attn_flash = True, **zkv_kw)).to('mps')
        ze = TransformerWrapper(num_tokens = 64, max_seq_len = 64, attn_layers = Decoder(attn_flash = False, **zkv_kw)).to('mps')
        ze.load_state_dict(zf.state_dict())
        o_zf, o_ze = zf(tokens), ze(tokens)
        o_zf.backward(go); o_ze.backward(go)
        torch.mps.synchronize()
        assert (o_zf - o_ze).abs().max().item() < 5e-4

    # cross-attention with rotary_pos_emb + flash
    x_q = torch.randn(2, 24, 128, device = 'mps')
    x_ctx = torch.randn(2, 36, 128, device = 'mps')
    ca_f = CrossAttender(dim = 128, depth = 1, heads = 4, rotary_pos_emb = True, attn_flash = True).to('mps')
    ca_e = CrossAttender(dim = 128, depth = 1, heads = 4, rotary_pos_emb = True, attn_flash = False).to('mps')
    ca_e.load_state_dict(ca_f.state_dict())
    assert (ca_f(x_q, context = x_ctx) - ca_e(x_q, context = x_ctx)).abs().max().item() < 5e-4

    # seamless CPU fallback when attn_flash = True
    cpu_model = TransformerWrapper(
        num_tokens = 64, max_seq_len = 64,
        attn_layers = Decoder(dim = 64, depth = 1, heads = 4, attn_flash = True, polar_pos_emb = True, attn_use_rel_proj_pos_bias = True)
    )
    cpu_out = cpu_model(torch.randint(0, 64, (2, 16)))
    cpu_out.mean().backward()
    assert torch.isfinite(cpu_out).all()

@param('cfg', (
    dict(polar_pos_emb = True),
    dict(polar_pos_emb = True, attn_lucid = True),
    dict(polar_pos_emb = True, attn_lucid = True, attn_lucid_chunk_size = 16),
    dict(rotary_pos_emb = True, attn_lucid = True, attn_lucid_chunk_size = 16),
    dict(attn_use_rel_proj_pos_bias = True, attn_rel_proj_max_dist = 32),
    dict(attn_use_rel_proj_pos_bias = True, attn_rel_proj_max_dist = 32, attn_lucid = True, attn_lucid_chunk_size = 16),
))
def test_mps_flash_cached_inference_past_max_seq_len(cfg):
    from x_transformers.autoregressive_wrapper import AutoregressiveWrapper

    torch.manual_seed(31)
    max_seq_len = 32
    base_kw = dict(dim = 64, depth = 2, heads = 4, verbose = False, **cfg)

    m_flash = AutoregressiveWrapper(
        TransformerWrapper(num_tokens = 64, max_seq_len = max_seq_len, attn_layers = Decoder(attn_flash = True, **base_kw))
    ).to('mps').eval()
    m_eager = AutoregressiveWrapper(
        TransformerWrapper(num_tokens = 64, max_seq_len = max_seq_len, attn_layers = Decoder(attn_flash = False, **base_kw))
    ).to('mps').eval()
    m_eager.load_state_dict(m_flash.state_dict())

    prompt = torch.randint(0, 64, (2, max_seq_len), device = 'mps')

    with torch.no_grad():
        # 1. extrapolated cached decode (restrict = False): flash cached vs eager non-cached
        out_f, out_e = prompt.clone(), prompt.clone()
        cf = None
        for _ in range(12):
            lf, cf = m_flash.net(out_f, cache = cf, return_intermediates = True)
            le = m_eager.net(out_e)
            assert (lf[:, -1] - le[:, -1]).abs().max().item() < 1e-3
            nxt = le[:, -1].argmax(dim = -1, keepdim = True)
            out_f = torch.cat((out_f, nxt), dim = -1)
            out_e = torch.cat((out_e, nxt), dim = -1)

        # 2. truncated sliding-window decode (restrict = True): flash cached vs eager cached
        out_f, out_e = prompt.clone(), prompt.clone()
        cf = ce = None
        for _ in range(16):
            for c in (cf, ce):
                if exists(c):
                    for inter in c.attn_intermediates:
                        if inter.layer_type == 'a':
                            inter.cached_kv = [t[..., -(max_seq_len - 1):, :] for t in inter.cached_kv]
            lf, cf = m_flash.net(out_f[:, -max_seq_len:], cache = cf, return_intermediates = True)
            le, ce = m_eager.net(out_e[:, -max_seq_len:], cache = ce, return_intermediates = True)
            assert (lf[:, -1] - le[:, -1]).abs().max().item() < 1e-3
            nxt = le[:, -1].argmax(dim = -1, keepdim = True)
            out_f = torch.cat((out_f, nxt), dim = -1)
            out_e = torch.cat((out_e, nxt), dim = -1)

        # 3. beam_search & variable-length prompts past max_seq_len
        assert torch.equal(
            m_flash.beam_search(prompt[:1], 8, beams = 2, cache_kv = True),
            m_eager.beam_search(prompt[:1], 8, beams = 2, cache_kv = True)
        )
        p_var = [torch.randint(0, 64, (12,), device = 'mps'), torch.randint(0, 64, (20,), device = 'mps')]
        assert torch.equal(
            m_flash.generate(p_var, 16, temperature = 0., cache_kv = True),
            m_eager.generate(p_var, 16, temperature = 0., cache_kv = True)
        )

# euclidean distance & minkowski hyperbolic (including learned per-head softplus curvature)

@param('score_kind', (
    'euclidean', 'antipodal_euclidean',
    'minkowski_scalar', 'minkowski_zero', 'minkowski_tiny', 'minkowski_learned_scalar', 'minkowski_learned_per_head',
    'geodesic_minkowski_scalar', 'geodesic_minkowski_zero', 'geodesic_minkowski_tiny',
    'geodesic_minkowski_learned_scalar', 'geodesic_minkowski_learned_per_head',
    'antipodal_minkowski_scalar', 'antipodal_minkowski_zero', 'antipodal_minkowski_tiny',
    'antipodal_minkowski_learned_scalar', 'antipodal_minkowski_learned_per_head'
))
@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('causal', (False, True))
def test_mps_flash_euclidean_and_minkowski_dtypes(score_kind, dtype, causal):
    torch.manual_seed(40)

    q, k, v = make_qkv(2, 4, 2, 97, 64, dtype = dtype)
    q_ref, k_ref, v_ref = (t.detach().float().clone().requires_grad_(True) for t in (q, k, v))
    grad_out = torch.randn_like(q)

    l2_distance = score_kind == 'euclidean'
    l2_distance_antipodal = score_kind == 'antipodal_euclidean'
    minkowski_geodesic = score_kind.startswith('geodesic_minkowski_')
    minkowski_antipodal = score_kind.startswith('antipodal_minkowski_')
    base_kind = score_kind.removeprefix('geodesic_').removeprefix('antipodal_') if (minkowski_geodesic or minkowski_antipodal) else score_kind
    raw_c = raw_c_ref = None

    if base_kind in ('euclidean', 'antipodal_euclidean'):
        curv = curv_ref = None
    elif base_kind == 'minkowski_scalar':
        curv = curv_ref = 1.25
    elif base_kind == 'minkowski_zero':
        curv = curv_ref = 0.0
    elif base_kind == 'minkowski_tiny':
        curv = curv_ref = 1e-6
    elif base_kind == 'minkowski_learned_scalar':
        raw_c = torch.tensor(-0.3, device = 'mps', dtype = torch.float32, requires_grad = True)
        raw_c_ref = raw_c.detach().clone().requires_grad_(True)
        curv = torch.nn.functional.softplus(raw_c)
        curv_ref = torch.nn.functional.softplus(raw_c_ref)
    else:
        raw_c = torch.tensor([-2.0, -0.2, 0.5, 1.5], device = 'mps', dtype = torch.float32, requires_grad = True)
        raw_c_ref = raw_c.detach().clone().requires_grad_(True)
        curv = torch.nn.functional.softplus(raw_c)
        curv_ref = torch.nn.functional.softplus(raw_c_ref)

    out, _ = Attend(causal = causal, l2_distance = l2_distance, l2_distance_antipodal = l2_distance_antipodal, flash = True)(q, k, v, minkowski_curvature = curv, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal)
    out.backward(grad_out)

    ref, _ = Attend(causal = causal, l2_distance = l2_distance, l2_distance_antipodal = l2_distance_antipodal, flash = False)(q_ref, k_ref, v_ref, minkowski_curvature = curv_ref, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal)
    ref.backward(grad_out.float())
    torch.mps.synchronize()

    tol = DTYPE_TOLS[dtype]
    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        tol,
        rtol = 1e-2 if dtype != torch.float32 else 0.
    )

    if exists(raw_c):
        curv_atol = tol * (8. if (dtype == torch.bfloat16 and raw_c.ndim == 0) else 4.)
        assert_grads_close((raw_c.grad,), (raw_c_ref.grad,), curv_atol, rtol = 2e-2 if dtype != torch.float32 else 1e-3)

@param('score_kind', ('euclidean', 'antipodal_euclidean', 'minkowski', 'geodesic_minkowski', 'antipodal_minkowski'))
@param('shape_cfg', (
    (4, 1, 64, 64, 64, 64),    # MQA
    (4, 2, 40, 73, 37, 51),    # cross-attn + odd non-square dims
    (4, 2, 96, 96, 128, 128),  # split_dkv = True (dim = 128)
    (4, 2, 64, 64, 256, 256),  # dim = 256
    (4, 2, 0, 16, 64, 64),     # empty q
    (4, 2, 16, 0, 64, 64),     # empty k
))
def test_mps_flash_euclidean_and_minkowski_shapes(score_kind, shape_cfg):
    torch.manual_seed(41)
    heads, kv_heads, q_len, k_len, dim_qk, dim_v = shape_cfg
    l2_distance = score_kind == 'euclidean'
    l2_distance_antipodal = score_kind == 'antipodal_euclidean'
    minkowski_geodesic = score_kind == 'geodesic_minkowski'
    minkowski_antipodal = score_kind == 'antipodal_minkowski'

    q = torch.randn(2, heads, q_len, dim_qk, device = 'mps', requires_grad = True)
    k = torch.randn(2, kv_heads, k_len, dim_qk, device = 'mps', requires_grad = True)
    v = torch.randn(2, kv_heads, k_len, dim_v, device = 'mps', requires_grad = True)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn(2, heads, q_len, dim_v, device = 'mps')

    raw_c = raw_c_ref = curv = curv_ref = None
    if score_kind in ('minkowski', 'geodesic_minkowski', 'antipodal_minkowski'):
        raw_c = torch.linspace(-1.5, 1.0, heads, device = 'mps', requires_grad = True)
        raw_c_ref = raw_c.detach().clone().requires_grad_(True)
        curv = torch.nn.functional.softplus(raw_c)
        curv_ref = torch.nn.functional.softplus(raw_c_ref)

    out = mps_flash_attention(
        q, k, v,
        causal = (q_len == k_len and q_len > 0),
        gqa_mod_layout = True,
        l2_distance = l2_distance,
        l2_distance_antipodal = l2_distance_antipodal,
        minkowski_curvature = curv,
        minkowski_geodesic = minkowski_geodesic,
        minkowski_antipodal = minkowski_antipodal,
    )
    out.backward(grad_out)

    if q_len == 0 or k_len == 0:
        assert out.shape == (2, heads, q_len, dim_v)
        assert (out == 0).all()
        assert all(torch.isfinite(t.grad).all() and (t.grad == 0).all() for t in (q, k, v))
        if exists(raw_c):
            assert torch.isfinite(raw_c.grad).all() and (raw_c.grad == 0).all()
        return

    ref, _ = Attend(causal = (q_len == k_len), l2_distance = l2_distance, l2_distance_antipodal = l2_distance_antipodal, flash = False)(q_ref, k_ref, v_ref, minkowski_curvature = curv_ref, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal)
    ref.backward(grad_out)
    torch.mps.synchronize()

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        2e-4
    )
    if exists(raw_c):
        assert_grads_close((raw_c.grad,), (raw_c_ref.grad,), 5e-4, rtol = 1e-3)

def test_mps_flash_minkowski_zero_curvature_matches_euclidean():
    torch.manual_seed(42)

    q, k, v = make_qkv(2, 4, 2, 80, 64)
    q2, k2, v2 = clone_for_grad(q, k, v)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    scale = 64 ** -0.5
    c_zero = torch.zeros(4, device = 'mps', requires_grad = True)
    c_zero_ref = torch.zeros(4, device = 'mps', requires_grad = True)

    out_e = mps_flash_attention(q, k, v, causal = True, scale = scale, gqa_mod_layout = True, l2_distance = True)
    out_e.backward(grad_out)

    out_m = mps_flash_attention(q2, k2, v2, causal = True, scale = 2. * scale, gqa_mod_layout = True, minkowski_curvature = c_zero)
    out_m.backward(grad_out)

    ref_m, _ = Attend(causal = True, scale = 2. * scale, flash = False)(q_ref, k_ref, v_ref, minkowski_curvature = c_zero_ref)
    ref_m.backward(grad_out)
    torch.mps.synchronize()

    assert_grads_close((out_m, q2.grad, k2.grad, v2.grad), (out_e, q.grad, k.grad, v.grad), 1e-5)
    assert_grads_close((c_zero.grad,), (c_zero_ref.grad,), 2e-4, rtol = 1e-3)

    # geodesic & antipodal geodesic at c = 0 also have exact finite curvature gradients
    for mink_kw in (dict(minkowski_geodesic = True), dict(minkowski_antipodal = True)):
        qf, kf, vf = clone_for_grad(q, k, v)
        qr, kr, vr = clone_for_grad(q, k, v)
        cf = torch.zeros(4, device = 'mps', requires_grad = True)
        cr = torch.zeros(4, device = 'mps', requires_grad = True)

        out_f = mps_flash_attention(qf, kf, vf, causal = True, gqa_mod_layout = True, minkowski_curvature = cf, **mink_kw)
        out_f.backward(grad_out)

        out_r, _ = Attend(causal = True, flash = False)(qr, kr, vr, minkowski_curvature = cr, **mink_kw)
        out_r.backward(grad_out)
        torch.mps.synchronize()

        assert_grads_close((out_f, qf.grad, kf.grad, vf.grad), (out_r, qr.grad, kr.grad, vr.grad), 2e-4)
        assert_grads_close((cf.grad,), (cr.grad,), 5e-4, rtol = 2e-3)

@param('score_kind', ('euclidean', 'antipodal_euclidean', 'minkowski', 'geodesic_minkowski', 'antipodal_minkowski'))
@param('feature_cfg', ('mask_sink_clamp', 'window_4d_mask', 'talking_heads', 'rotary_xpos', 'pope_rel_proj'))
def test_mps_flash_euclidean_and_minkowski_features(score_kind, feature_cfg):
    from x_transformers.x_transformers import RotaryEmbedding, PolarEmbedding, RelativeProjPositionalBias, apply_rotary_to_qk, apply_polar_to_qk

    torch.manual_seed(43)
    b, h, kvh, n, d = 2, 4, 2, 64, 64
    q, k, v = make_qkv(b, h, kvh, n, d)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    l2_distance = score_kind == 'euclidean'
    l2_distance_antipodal = score_kind == 'antipodal_euclidean'
    minkowski_geodesic = score_kind == 'geodesic_minkowski'
    minkowski_antipodal = score_kind == 'antipodal_minkowski'
    raw_c = raw_c_ref = curv = curv_ref = None
    if score_kind in ('minkowski', 'geodesic_minkowski', 'antipodal_minkowski'):
        raw_c = torch.tensor([-1.2, 0.0, 0.7, 1.8], device = 'mps', requires_grad = True)
        raw_c_ref = raw_c.detach().clone().requires_grad_(True)
        curv = torch.nn.functional.softplus(raw_c)
        curv_ref = torch.nn.functional.softplus(raw_c_ref)

    if feature_cfg == 'mask_sink_clamp':
        mask = torch.ones(b, n, device = 'mps', dtype = torch.bool)
        mask[0, 40:] = False
        mask[1, :] = False
        sink = torch.randn(b, h, n, device = 'mps', requires_grad = True)
        sink_ref = sink.detach().clone().requires_grad_(True)

        out = mps_flash_attention(
            q, k, v,
            causal = True,
            key_mask = mask,
            softclamp_value = 15.,
            sink_logits = sink,
            gqa_mod_layout = True,
            l2_distance = l2_distance,
            l2_distance_antipodal = l2_distance_antipodal,
            minkowski_curvature = curv,
            minkowski_geodesic = minkowski_geodesic,
            minkowski_antipodal = minkowski_antipodal,
        )
        out.backward(grad_out)

        ref, _ = Attend(causal = True, softclamp_logits = True, logit_softclamp_value = 15., l2_distance = l2_distance, l2_distance_antipodal = l2_distance_antipodal, flash = False)(
            q_ref, k_ref, v_ref, mask = mask, sink_logits = sink_ref, minkowski_curvature = curv_ref, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal
        )
        ref.backward(grad_out)
        torch.mps.synchronize()

        assert_grads_close((out, q.grad, k.grad, v.grad, sink.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad, sink_ref.grad), 2e-4)

    elif feature_cfg == 'window_4d_mask':
        pos = torch.arange(n, device = 'mps')
        win_mask = (pos[None, :] <= pos[:, None]) & (pos[None, :] >= pos[:, None] - 23)
        m4 = torch.rand(b, h, n, n, device = 'mps') > 0.25
        m4[:, :, :, 0] = True

        out = mps_flash_attention(
            q, k, v,
            causal = True,
            window_size = 24,
            attn_mask = m4,
            gqa_mod_layout = True,
            l2_distance = l2_distance,
            l2_distance_antipodal = l2_distance_antipodal,
            minkowski_curvature = curv,
            minkowski_geodesic = minkowski_geodesic,
            minkowski_antipodal = minkowski_antipodal,
        )
        out.backward(grad_out)

        ref, _ = Attend(causal = False, l2_distance = l2_distance, l2_distance_antipodal = l2_distance_antipodal, flash = False)(
            q_ref, k_ref, v_ref, mask = m4 & rearrange(win_mask, 'i j -> 1 1 i j'), minkowski_curvature = curv_ref, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal
        )
        ref.backward(grad_out)
        torch.mps.synchronize()

        assert_grads_close((out, q.grad, k.grad, v.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad), 2e-4)

    elif feature_cfg == 'talking_heads':
        kw = dict(
            heads = h,
            causal = True,
            pre_talking_heads = True,
            post_talking_heads = True,
            pre_scale_post_talking_heads = True,
            l2_distance = l2_distance,
            l2_distance_antipodal = l2_distance_antipodal,
        )
        flash_attend = Attend(flash_fn = mps_flash_attention, **kw).to('mps')
        eager_attend = Attend(flash = False, **kw).to('mps')
        with torch.no_grad():
            for p in flash_attend.parameters():
                p.normal_(0., 0.2)
            eager_attend.load_state_dict(flash_attend.state_dict())

        out, _ = flash_attend(q, k, v, minkowski_curvature = curv, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal)
        out.backward(grad_out)

        ref, _ = eager_attend(q_ref, k_ref, v_ref, minkowski_curvature = curv_ref, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal)
        ref.backward(grad_out)
        torch.mps.synchronize()

        assert_grads_close((out, q.grad, k.grad, v.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad), 3e-4)
        for pf, pe in zip(flash_attend.parameters(), eager_attend.parameters()):
            assert_grads_close((pf.grad,), (pe.grad,), 3e-4, rtol = 1e-3)

    elif feature_cfg == 'rotary_xpos':
        rope = RotaryEmbedding(d, use_xpos = True).to('mps')
        rotary_emb = rope.forward_from_seq_len(n)

        out = mps_flash_attention(
            q, k, v,
            causal = True,
            rotary_pos_emb = rotary_emb,
            pos_emb_prefix_kv = 4,
            gqa_mod_layout = True,
            l2_distance = l2_distance,
            l2_distance_antipodal = l2_distance_antipodal,
            minkowski_curvature = curv,
            minkowski_geodesic = minkowski_geodesic,
            minkowski_antipodal = minkowski_antipodal,
        )
        out.backward(grad_out)

        qr, kr = apply_rotary_to_qk(q_ref, k_ref, rotary_emb, prefix_kv = 4)
        ref, _ = Attend(causal = True, l2_distance = l2_distance, l2_distance_antipodal = l2_distance_antipodal, flash = False)(qr, kr, v_ref, minkowski_curvature = curv_ref, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal)
        ref.backward(grad_out)
        torch.mps.synchronize()

        assert_grads_close((out, q.grad, k.grad, v.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad), 3e-4, rtol = 1e-3)

    else:  # pope_rel_proj
        pope = PolarEmbedding(d, heads = h).to('mps')
        pope_ref = PolarEmbedding(d, heads = h).to('mps')
        with torch.no_grad():
            pope.learned_bias.uniform_(-1.0, 0.0)
            pope_ref.load_state_dict(pope.state_dict())

        rel_proj = RelativeProjPositionalBias(dim = 32, heads = h, num_distance_basis = 8, max_dist = n).to('mps')
        rel_proj_ref = RelativeProjPositionalBias(dim = 32, heads = h, num_distance_basis = 8, max_dist = n).to('mps')
        with torch.no_grad():
            rel_proj.distance_bank.normal_(0., 0.2)
            rel_proj_ref.load_state_dict(rel_proj.state_dict())

        x_in = torch.randn(b, n, 32, device = 'mps')
        rel_w = rel_proj.to_distance_weights(x_in)
        pos = torch.arange(n, device = 'mps')
        polar_emb = pope(pos)

        out = mps_flash_attention(
            q, k, v,
            causal = True,
            polar_pos_emb = polar_emb,
            rel_proj_pos_bias = (rel_w, rel_proj.distance_bank),
            gqa_mod_layout = True,
            l2_distance = l2_distance,
            l2_distance_antipodal = l2_distance_antipodal,
            minkowski_curvature = curv,
            minkowski_geodesic = minkowski_geodesic,
            minkowski_antipodal = minkowski_antipodal,
        )
        out.backward(grad_out)

        qp, kp = apply_polar_to_qk(q_ref, k_ref, pope_ref(pos))
        rel_bias = rel_proj_ref(x_in, seq_len_k = n)
        from x_transformers.attend.flash_utils import default_score_scale
        pope_scale = default_score_scale(d, l2_distance_antipodal = l2_distance_antipodal, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal)
        ref, _ = Attend(causal = True, scale = pope_scale, l2_distance = l2_distance, l2_distance_antipodal = l2_distance_antipodal, flash = False)(qp, kp, v_ref, attn_bias = rel_bias, minkowski_curvature = curv_ref, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal)
        ref.backward(grad_out)
        torch.mps.synchronize()

        assert_grads_close(
            (out, q.grad, k.grad, v.grad, pope.learned_bias.grad, rel_proj.distance_bank.grad),
            (ref, q_ref.grad, k_ref.grad, v_ref.grad, pope_ref.learned_bias.grad, rel_proj_ref.distance_bank.grad),
            3e-4, rtol = 1e-3
        )

    if exists(raw_c):
        assert_grads_close((raw_c.grad,), (raw_c_ref.grad,), 5e-4, rtol = 2e-3)

@param('mode', ('l2_rotary', 'l2_pope', 'antipodal_rotary', 'antipodal_pope', 'minkowski_rotary', 'minkowski_pope_rel_proj', 'geodesic_minkowski_rotary', 'geodesic_minkowski_pope_rel_proj', 'antipodal_minkowski_rotary', 'antipodal_minkowski_pope_rel_proj'))
def test_mps_flash_e2e_euclidean_and_hyperbolic(mode, monkeypatch):
    import x_transformers.x_transformers as xt

    torch.manual_seed(44)
    is_l2 = mode.startswith('l2_')
    is_geod_mink = mode.startswith('geodesic_minkowski_')
    is_antipodal_mink = mode.startswith('antipodal_minkowski_')
    is_antipodal = mode.startswith('antipodal_') and not is_antipodal_mink
    is_hyp = not (is_l2 or is_antipodal)
    use_pope = 'pope' in mode
    use_rel_proj = 'rel_proj' in mode

    decoder_kwargs = dict(
        dim = 128,
        depth = 2,
        heads = 4,
        attn_kv_heads = 2,
        attn_num_mem_kv = 0 if use_pope else 4,
        rotary_pos_emb = not use_pope,
        polar_pos_emb = use_pope,
        attn_use_rel_proj_pos_bias = use_rel_proj,
        attn_rel_proj_max_dist = 48,
        attn_l2_distance = is_l2,
        attn_l2_distance_antipodal = is_antipodal,
        attn_hyperbolic = is_hyp and not (is_geod_mink or is_antipodal_mink),
        attn_hyperbolic_geodesic = is_geod_mink,
        attn_hyperbolic_antipodal = is_antipodal_mink,
        attn_hyperbolic_curvature = 0.8,
        attn_hyperbolic_learned_curvature = is_hyp,
        verbose = False
    )

    flash_model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 128,
        attn_layers = Decoder(attn_flash = True, **decoder_kwargs)
    ).to('mps')

    eager_model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 128,
        attn_layers = Decoder(attn_flash = False, **decoder_kwargs)
    ).to('mps')

    with torch.no_grad():
        for name, param in flash_model.named_parameters():
            if 'raw_curvature' in name:
                param.copy_(torch.linspace(-1.0, 1.0, param.numel(), device = 'mps'))
            elif 'learned_bias' in name or 'distance_bank' in name:
                param.uniform_(-0.5, 0.5)
        eager_model.load_state_dict(flash_model.state_dict())

    tokens = torch.randint(0, 128, (2, 48), device = 'mps')
    grad_out = torch.randn(2, 48, 128, device = 'mps')

    with monkeypatch.context() as mp:
        def forbid(name):
            def _boom(*args, **kwargs):
                raise AssertionError(f'{name} should have been fused into mps_flash_attention')
            return _boom

        if not use_pope:
            mp.setattr(xt, 'apply_rotary_pos_emb', forbid('apply_rotary_pos_emb'))
        if use_pope:
            mp.setattr(xt, 'apply_polar_pos_emb', forbid('apply_polar_pos_emb'))
        if use_rel_proj:
            mp.setattr(xt.RelativeProjPositionalBias, 'forward', forbid('RelativeProjPositionalBias.forward'))

        flash_logits = flash_model(tokens)
        flash_logits.backward(grad_out)

    eager_logits = eager_model(tokens)
    eager_logits.backward(grad_out)
    torch.mps.synchronize()

    assert (flash_logits - eager_logits).abs().max().item() < 5e-4
    for (name, p_flash), (_, p_eager) in zip(flash_model.named_parameters(), eager_model.named_parameters()):
        assert exists(p_flash.grad) and exists(p_eager.grad), f'missing grad for {name}'
        assert torch.allclose(p_flash.grad, p_eager.grad, atol = 2e-3, rtol = 5e-3), f'grad mismatch for {name}'

    # cached autoregressive decode equivalence
    flash_model.eval()
    eager_model.eval()
    with torch.no_grad():
        full_eager = eager_model(tokens)
        prefix, cache = flash_model(tokens[:, :30], return_intermediates = True)
        steps = [prefix]
        for t in range(30, 48):
            step_logits, cache = flash_model(tokens[:, :t + 1], cache = cache, return_intermediates = True)
            steps.append(step_logits[:, -1:])
        torch.mps.synchronize()
        assert (full_eager - torch.cat(steps, dim = 1)).abs().max().item() < 5e-4

@param('drop_first', (False, True))
def test_mps_flash_causal_self_kv_mask(drop_first, monkeypatch):
    import x_transformers.attend.attend as attend_mod

    torch.manual_seed(0)
    dev = torch.device('mps')

    q = torch.randn(2, 4, 65, 64, device = dev, requires_grad = True)
    k = torch.randn(2, 2, 65, 64, device = dev, requires_grad = True)
    v = torch.randn(2, 2, 65, 64, device = dev, requires_grad = True)

    kv_mask = torch.rand(2, 65, device = dev) > 0.3
    kv_mask[0, :5] = not drop_first
    kv_mask[1, 0] = True

    out = mps_flash_attention(q, k, v, causal = True, key_mask = kv_mask, gqa_mod_layout = True)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    q_ref, k_ref, v_ref = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    pos = torch.arange(65, device = dev)
    eff_mask = rearrange(kv_mask, 'b j -> b 1 1 j') & (pos[None, :] <= pos[:, None])
    sim = torch.einsum('bhid,bhjd->bhij', q_ref, k_ref.repeat(1, 2, 1, 1)) * (64 ** -0.5)
    attn = sim.masked_fill(~eff_mask, -1e9).softmax(dim = -1).masked_fill(~eff_mask.any(dim = -1, keepdim = True), 0.)
    ref = torch.einsum('bhij,bhjd->bhid', attn, v_ref.repeat(1, 2, 1, 1))
    ref.backward(grad_out)

    assert not any(t.isnan().any() for t in (out, q.grad, k.grad, v.grad))
    assert_grads_close((out, q.grad, k.grad, v.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad), 1e-3, rtol = 1e-3)

    if drop_first:
        return

    flash_model = TransformerWrapper(num_tokens = 64, max_seq_len = 64, attn_layers = Decoder(dim = 64, depth = 2, heads = 4, attn_flash = True)).to(dev)
    eager_model = TransformerWrapper(num_tokens = 64, max_seq_len = 64, attn_layers = Decoder(dim = 64, depth = 2, heads = 4, attn_flash = False)).to(dev)
    eager_model.load_state_dict(flash_model.state_dict())

    tokens = torch.randint(0, 64, (2, 48), device = dev)
    self_kv_mask = torch.rand(2, 48, device = dev) > 0.25
    self_kv_mask[:, 0] = True
    g = torch.randn(2, 48, 64, device = dev)

    calls = 0
    orig_fn = attend_mod.mps_flash_attention
    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_fn(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(attend_mod, 'mps_flash_attention', spy)
        flash_out = flash_model(tokens, self_attn_kv_mask = self_kv_mask)
        flash_out.backward(g)

    assert calls == 2
    eager_out = eager_model(tokens, self_attn_kv_mask = self_kv_mask)
    eager_out.backward(g)

    assert (flash_out - eager_out).abs().max().item() < 5e-4
    for (_, p_f), (_, p_e) in zip(flash_model.named_parameters(), eager_model.named_parameters()):
        assert torch.allclose(p_f.grad, p_e.grad, atol = 1e-3, rtol = 2e-3)

@param('cog_signed', (True, 2, [0, 3]))
@param('talking', (False, True))
def test_mps_flash_cog_signed(cog_signed, talking):
    torch.manual_seed(0)
    q, k, v = make_qkv(2, 4, 2, 64, 64)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    attend_kwargs = dict(
        heads = 4,
        causal = True,
        cog_signed = cog_signed,
        head_learned_sink = True,
        softclamp_logits = True,
        logit_softclamp_value = 20.,
        pre_talking_heads = talking,
        post_talking_heads = talking,
        pre_scale_post_talking_heads = talking,
    )
    a_flash = Attend(flash = True, **attend_kwargs).to('mps')
    a_eager = Attend(flash = False, **attend_kwargs).to('mps')
    with torch.no_grad():
        for p in a_flash.parameters():
            p.uniform_(-0.5, 0.5)
    a_eager.load_state_dict(a_flash.state_dict())

    out, _ = a_flash(q, k, v)
    out.backward(grad_out)
    ref, _ = a_eager(q_ref, k_ref, v_ref)
    ref.backward(grad_out)
    torch.mps.synchronize()

    assert_grads_close(
        (out, q.grad, k.grad, v.grad, *(p.grad for p in a_flash.parameters())),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad, *(p.grad for p in a_eager.parameters())),
        2e-4
    )

@param('attn_cog_signed', ([0, 2], (True, [1, 3])))
def test_mps_flash_cog_signed_e2e(attn_cog_signed, monkeypatch):
    import x_transformers.attend.attend as attend_mod

    torch.manual_seed(0)
    dev = torch.device('mps')
    dec_kwargs = dict(
        dim = 64,
        depth = 2,
        heads = 4,
        attn_kv_heads = 2,
        rotary_pos_emb = True,
        attn_head_learned_sink = True,
        attn_cog_signed = attn_cog_signed,
    )

    flash_model = TransformerWrapper(num_tokens = 32, max_seq_len = 32, attn_layers = Decoder(attn_flash = True, **dec_kwargs)).to(dev)
    eager_model = TransformerWrapper(num_tokens = 32, max_seq_len = 32, attn_layers = Decoder(attn_flash = False, **dec_kwargs)).to(dev)
    eager_model.load_state_dict(flash_model.state_dict())

    tokens = torch.randint(0, 32, (2, 24), device = dev)
    grad_out = torch.randn(2, 24, 32, device = dev)

    calls = 0
    orig_fn = attend_mod.mps_flash_attention
    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_fn(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(attend_mod, 'mps_flash_attention', spy)
        flash_logits = flash_model(tokens)
        flash_logits.backward(grad_out)

    assert calls == 2

    eager_logits = eager_model(tokens)
    eager_logits.backward(grad_out)
    torch.mps.synchronize()

    assert (flash_logits - eager_logits).abs().max().item() < 5e-4
    for (_, p_f), (_, p_e) in zip(flash_model.named_parameters(), eager_model.named_parameters()):
        assert torch.allclose(p_f.grad, p_e.grad, atol = 1e-3, rtol = 2e-3)
