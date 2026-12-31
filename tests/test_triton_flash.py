import os
import pytest
param = pytest.mark.parametrize

import torch
from einops import rearrange

from x_transformers import Attend, Decoder, TransformerWrapper
from x_transformers.attend import exists
from x_transformers.attend.lucid import lucid_precondition_torch
from x_transformers.attend.triton_flash import (
    HAS_TRITON,
    is_triton_flash_available,
    is_triton_interpret,
    triton_flash_attention,
    triton_lucid_attention,
    triton_lucid_decode,
    triton_lucid_precondition,
)

pytestmark = pytest.mark.skipif(
    not is_triton_flash_available(),
    reason = 'Triton with CUDA/XPU (or TRITON_INTERPRET=1) not available'
)

@pytest.fixture(autouse = True)
def disable_tf32():
    if not torch.cuda.is_available():
        yield
        return

    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn

def triton_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    return torch.device('cpu')

DTYPE_TOLS = {
    torch.float32:  2e-4,
    torch.float16:  1e-2,
    torch.bfloat16: 5e-2,
}

def make_qkv(batch, heads, kv_heads, seq_len, dim_qk, dim_v = None, dtype = torch.float32):
    dev = triton_device()
    dim_v = dim_qk if not exists(dim_v) else dim_v
    q = torch.randn(batch, heads, seq_len, dim_qk, device = dev, dtype = dtype, requires_grad = True)
    k = torch.randn(batch, kv_heads, seq_len, dim_qk, device = dev, dtype = dtype, requires_grad = True)
    v = torch.randn(batch, kv_heads, seq_len, dim_v, device = dev, dtype = dtype, requires_grad = True)
    return q, k, v

def clone_for_grad(*tensors):
    return tuple(t.detach().clone().requires_grad_(True) for t in tensors)

def assert_grads_close(actual, expected, atol, rtol = 0.):
    for a, b in zip(actual, expected):
        assert torch.isfinite(a).all()
        assert torch.allclose(a.float(), b.float(), atol = atol, rtol = rtol)

def assert_fd_close(loss_fn, checks, eps = 2e-3, tol = 5e-3):
    with torch.no_grad():
        for tensor, idx in checks:
            orig = tensor[idx].item()
            tensor[idx] = orig + eps
            lp = loss_fn()
            tensor[idx] = orig - eps
            lm = loss_fn()
            tensor[idx] = orig
            fd = ((lp.double() - lm.double()).sum() / (2 * eps)).item()
            assert abs(fd - tensor.grad[idx].item()) < tol

# flash attention

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('causal', (False, True))
@param('dim_head', (32, 64))
@param('kv_heads', (2, 4))
def test_triton_flash_attention(dtype, causal, dim_head, kv_heads):
    if dtype == torch.bfloat16 and is_triton_interpret():
        pytest.skip('Triton interpreter create_dot does not unpack bfloat16 uint16 storage (verified via SM80 PTX test)')

    torch.manual_seed(0)
    seq_len = 41 if is_triton_interpret() else 137

    q, k, v = make_qkv(2, 4, kv_heads, seq_len, dim_head, dtype = dtype)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    out, _ = Attend(causal = causal, flash_fn = triton_flash_attention)(q, k, v)
    out.backward(grad_out)

    ref, _ = Attend(causal = causal, flash = False)(q_ref, k_ref, v_ref)
    ref.backward(grad_out)

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        DTYPE_TOLS[dtype]
    )

@param('dim_qk,dim_v', ((7, 15), (64, 32), (37, 29), (128, 64), (256, 256)))
def test_triton_flash_head_dims(dim_qk, dim_v):
    torch.manual_seed(1)
    dev = triton_device()
    seq_len = 35 if is_triton_interpret() else 96

    q, k, v = make_qkv(2, 4, 2, seq_len, dim_qk, dim_v, dtype = torch.float16)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn(2, 4, seq_len, dim_v, device = dev, dtype = torch.float16)

    out, _ = Attend(causal = True, flash_fn = triton_flash_attention)(q, k, v)
    out.backward(grad_out)

    ref, _ = Attend(causal = True, flash = False)(q_ref, k_ref, v_ref)
    ref.backward(grad_out)

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        DTYPE_TOLS[torch.float16]
    )

@param('softclamp', (False, True))
@param('sink_mode', ('none', '1d', '3d'))
@param('use_mask', (False, True))
@param('use_bias', (False, True))
def test_triton_flash_fused_features(softclamp, sink_mode, use_mask, use_bias):
    torch.manual_seed(2)
    dev = triton_device()
    seq_len = 37 if is_triton_interpret() else 96

    q, k, v = make_qkv(2, 4, 2, seq_len, 32)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    mask = None
    if use_mask:
        mask = torch.ones(2, seq_len, device = dev, dtype = torch.bool)
        mask[0, seq_len // 2:] = False
        mask[1, :] = False

    bias = torch.randn(1, 4, seq_len, seq_len, device = dev, requires_grad = True) if use_bias else None
    bias_ref = bias.detach().clone().requires_grad_(True) if use_bias else None

    sink = torch.randn(2, 4, seq_len, device = dev, requires_grad = True) if sink_mode == '3d' else None
    sink_ref = sink.detach().clone().requires_grad_(True) if exists(sink) else None

    attend_kwargs = dict(
        heads = 4,
        causal = True,
        head_learned_sink = (sink_mode == '1d'),
        softclamp_logits = softclamp,
        logit_softclamp_value = 20.,
    )

    flash_attend = Attend(flash_fn = triton_flash_attention, **attend_kwargs).to(dev)
    eager_attend = Attend(flash = False, **attend_kwargs).to(dev)

    if sink_mode == '1d':
        with torch.no_grad():
            flash_attend.head_attn_sink.normal_()
            eager_attend.head_attn_sink.copy_(flash_attend.head_attn_sink)

    out, _ = flash_attend(q, k, v, mask = mask, attn_bias = bias, sink_logits = sink)
    out.backward(grad_out)

    ref, _ = eager_attend(q_ref, k_ref, v_ref, mask = mask, attn_bias = bias_ref, sink_logits = sink_ref)
    ref.backward(grad_out)

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        2e-4
    )

    if use_bias:
        assert_grads_close((bias.grad,), (bias_ref.grad,), 2e-4)
    if sink_mode == '1d':
        assert_grads_close((flash_attend.head_attn_sink.grad,), (eager_attend.head_attn_sink.grad,), 2e-4)
    elif sink_mode == '3d':
        assert_grads_close((sink.grad,), (sink_ref.grad,), 2e-4)

def test_triton_flash_sliding_window():
    torch.manual_seed(3)
    dev = triton_device()
    seq_len = 48 if is_triton_interpret() else 128
    win = 16 if is_triton_interpret() else 32

    q, k, v = make_qkv(2, 4, 4, seq_len, 32)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    out = triton_flash_attention(q, k, v, causal = True, window_size = win)
    out.backward(grad_out)

    pos = torch.arange(seq_len, device = dev)
    window_mask = (pos[None, :] <= pos[:, None]) & (pos[None, :] >= pos[:, None] - (win - 1))
    ref, _ = Attend(causal = False, flash = False)(q_ref, k_ref, v_ref, mask = rearrange(window_mask, 'i j -> 1 1 i j'))
    ref.backward(grad_out)

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        2e-4
    )

def test_triton_flash_dropout_gradcheck():
    torch.manual_seed(13)
    q, k, v = make_qkv(1, 2, 2, 24, 16)
    grad_out = torch.randn_like(q)

    out = triton_flash_attention(q, k, v, causal = True, dropout_p = 0.25)
    out.backward(grad_out)
    assert all(torch.isfinite(t).all() for t in (out, q.grad, k.grad, v.grad))

    q2, k2, v2 = clone_for_grad(q, k, v)

    def loss_fn():
        torch.manual_seed(1234)
        return triton_flash_attention(q2, k2, v2, causal = True, dropout_p = 0.3) * grad_out

    loss_fn().sum().backward()
    assert_fd_close(loss_fn, ((q2, (0, 0, 5, 3)), (k2, (0, 0, 5, 3)), (v2, (0, 0, 5, 3))))

@param('mask_kind', ('2d', '3d_batch', '3d_heads', '4d_shared', '4d_full'))
@param('causal', (False, True))
def test_triton_flash_full_attn_mask(mask_kind, causal):
    torch.manual_seed(9)
    dev = triton_device()

    batch, heads, kv_heads, seq_len = 2, 4, 2, 37
    q, k, v = make_qkv(batch, heads, kv_heads, seq_len, 32)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    specs = {
        '2d':        ((seq_len, seq_len),             (17, slice(None)),       'i j -> 1 1 i j'),
        '3d_batch':  ((batch, seq_len, seq_len),      (0, 11, slice(None)),    'b i j -> b 1 i j'),
        '3d_heads':  ((heads, seq_len, seq_len),      (2, 19, slice(None)),    'h i j -> 1 h i j'),
        '4d_shared': ((batch, 1, seq_len, seq_len),   (1, 0, 23, slice(None)), None),
        '4d_full':   ((batch, heads, seq_len, seq_len), (0, 1, 29, slice(None)), None),
    }
    mask_shape, dead_idx, ref_pat = specs[mask_kind]
    attn_mask = torch.rand(*mask_shape, device = dev) > 0.35
    attn_mask[dead_idx] = False

    if causal:
        eye = torch.eye(seq_len, device = dev, dtype = torch.bool).view(*((1,) * (attn_mask.ndim - 2)), seq_len, seq_len)
        attn_mask = attn_mask | (eye & attn_mask.any(dim = -1, keepdim = True))

    ref_mask = rearrange(attn_mask, ref_pat) if exists(ref_pat) else attn_mask

    out = triton_flash_attention(q, k, v, causal = causal, attn_mask = attn_mask, gqa_mod_layout = True)
    out.backward(grad_out)

    ref, _ = Attend(causal = causal, flash = False)(q_ref, k_ref, v_ref, mask = ref_mask)
    ref.backward(grad_out)

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        2e-4
    )

@param('q_len,k_len', ((23, 41), (39, 19)))
@param('mask_mode', ('none', 'key_mask', 'full_mask', 'both'))
def test_triton_flash_cross_attention(q_len, k_len, mask_mode):
    torch.manual_seed(10)
    dev = triton_device()

    batch, heads, kv_heads, dim_qk, dim_v = 2, 4, 2, 32, 24
    q = torch.randn(batch, heads, q_len, dim_qk, device = dev, requires_grad = True)
    k = torch.randn(batch, kv_heads, k_len, dim_qk, device = dev, requires_grad = True)
    v = torch.randn(batch, kv_heads, k_len, dim_v, device = dev, requires_grad = True)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn(batch, heads, q_len, dim_v, device = dev)

    key_mask = None
    attn_mask = None
    if mask_mode in ('key_mask', 'both'):
        key_mask = torch.ones(batch, k_len, device = dev, dtype = torch.bool)
        key_mask[0, k_len // 2:] = False
    if mask_mode in ('full_mask', 'both'):
        attn_mask = torch.rand(batch, heads, q_len, k_len, device = dev) > 0.35
        attn_mask[1, 2, 5, :] = False

    ref_mask = None
    if exists(key_mask):
        ref_mask = rearrange(key_mask, 'b j -> b 1 1 j')
    if exists(attn_mask):
        ref_mask = (ref_mask & attn_mask) if exists(ref_mask) else attn_mask

    out = triton_flash_attention(q, k, v, causal = False, key_mask = key_mask, attn_mask = attn_mask, gqa_mod_layout = True)
    out.backward(grad_out)

    ref, _ = Attend(causal = False, flash = False)(q_ref, k_ref, v_ref, mask = ref_mask)
    ref.backward(grad_out)

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        2e-4
    )

# talking heads

@param('pre,post,pre_scale_post', (
    (True, False, False),
    (False, True, False),
    (False, False, True),
    (True, True, False),
    (True, True, True),
))
@param('causal', (False, True))
@param('kv_heads', (2, 4))
def test_triton_flash_talking_heads(pre, post, pre_scale_post, causal, kv_heads):
    torch.manual_seed(7)
    dev = triton_device()
    seq_len = 25 if is_triton_interpret() else 65

    q, k, v = make_qkv(2, 4, kv_heads, seq_len, 32)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    mask = torch.ones(2, seq_len, device = dev, dtype = torch.bool)
    mask[0, seq_len // 2:] = False

    attend_kwargs = dict(
        heads = 4,
        causal = causal,
        pre_talking_heads = pre,
        post_talking_heads = post,
        pre_scale_post_talking_heads = pre_scale_post
    )

    flash_attend = Attend(flash_fn = triton_flash_attention, **attend_kwargs).to(dev)
    eager_attend = Attend(flash = False, **attend_kwargs).to(dev)

    with torch.no_grad():
        for p_flash, p_eager in zip(flash_attend.parameters(), eager_attend.parameters()):
            p_flash.normal_(0., 0.3)
            p_eager.copy_(p_flash)

    out, _ = flash_attend(q, k, v, mask = mask)
    out.backward(grad_out)

    ref, _ = eager_attend(q_ref, k_ref, v_ref, mask = mask)
    ref.backward(grad_out)

    assert_grads_close(
        (out, q.grad, k.grad, v.grad, *(p.grad for p in flash_attend.parameters())),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad, *(p.grad for p in eager_attend.parameters())),
        atol = 3e-4,
        rtol = 1e-4
    )

def test_triton_flash_talking_heads_full_mask_and_many_heads():
    torch.manual_seed(11)
    dev = triton_device()

    # H = 20 -> H_PAD = 32, R_CHUNK = 8
    batch, heads, kv_heads, seq_len, dim = 1, 20, 4, 21, 16
    q, k, v = make_qkv(batch, heads, kv_heads, seq_len, dim)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    mask = torch.rand(batch, heads, seq_len, seq_len, device = dev) > 0.35
    mask[0, :, 7, :] = False
    eye = torch.eye(seq_len, device = dev, dtype = torch.bool)[None, None]
    mask = mask | (eye & mask.any(dim = -1, keepdim = True))

    attend_kwargs = dict(
        heads = heads,
        causal = True,
        pre_talking_heads = True,
        post_talking_heads = True,
        pre_scale_post_talking_heads = True,
        softclamp_logits = True,
        logit_softclamp_value = 25.,
        head_learned_sink = True
    )
    flash_attend = Attend(flash_fn = triton_flash_attention, **attend_kwargs).to(dev)
    eager_attend = Attend(flash = False, **attend_kwargs).to(dev)

    with torch.no_grad():
        for pf, pe in zip(flash_attend.parameters(), eager_attend.parameters()):
            pf.normal_(0., 0.15)
            pe.copy_(pf)

    out, _ = flash_attend(q, k, v, mask = mask)
    out.backward(grad_out)

    ref, _ = eager_attend(q_ref, k_ref, v_ref, mask = mask)
    ref.backward(grad_out)

    assert_grads_close(
        (out, q.grad, k.grad, v.grad, *(p.grad for p in flash_attend.parameters())),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad, *(p.grad for p in eager_attend.parameters())),
        atol = 5e-4,
        rtol = 2e-4
    )

# lucid attention & decode

@param('use_beta', (False, True))
@param('chunk_size', (None, 20))
@param('use_mask', (False, True))
@param('dim_k,dim_v', ((32, 32), (64, 32)))
def test_triton_lucid_attention(use_beta, chunk_size, use_mask, dim_k, dim_v):
    torch.manual_seed(4)
    dev = triton_device()
    seq_len = 37 if is_triton_interpret() else 97

    q, k, v = make_qkv(2, 4, 2, seq_len, dim_k, dim_v)
    beta = (2. * torch.randn(2, 2, seq_len, device = dev).sigmoid()).detach().requires_grad_(True) if use_beta else None

    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    beta_ref = beta.detach().clone().requires_grad_(True) if use_beta else None
    grad_out = torch.randn(2, 4, seq_len, dim_v, device = dev)

    key_mask = None
    if use_mask:
        key_mask = torch.ones(2, seq_len, device = dev, dtype = torch.bool)
        key_mask[0, seq_len // 2:] = False
        key_mask[1, :] = False

    out = triton_lucid_attention(q, k, v, beta = beta, chunk_size = chunk_size, key_mask = key_mask, gqa_mod_layout = True)
    out.backward(grad_out)

    precond_ref = lucid_precondition_torch(k_ref, v_ref, beta = beta_ref, scale = dim_k ** -0.5, chunk_size = chunk_size, key_mask = key_mask)
    ref, _ = Attend(causal = True, flash = False)(q_ref, k_ref, precond_ref, mask = key_mask)
    ref.backward(grad_out)

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        5e-4
    )
    if use_beta:
        assert_grads_close((beta.grad,), (beta_ref.grad,), 5e-4)

@param('use_beta', (False, True))
@param('chunk_size', (None, 16))
@param('gqa_mod_layout', (False, True))
def test_triton_lucid_decode(use_beta, chunk_size, gqa_mod_layout):
    torch.manual_seed(5)
    dev = triton_device()

    q = torch.randn(2, 8, 36, 48, device = dev)
    k = torch.randn(2, 2, 36, 48, device = dev)
    v = torch.randn(2, 2, 36, 32, device = dev)
    beta = 2. * torch.randn(2, 2, 36, device = dev).sigmoid() if use_beta else None

    with torch.no_grad():
        out_full = triton_lucid_attention(q, k, v, beta = beta, chunk_size = chunk_size, gqa_mod_layout = gqa_mod_layout)

        k_cache = k[:, :, :20]
        y_cache = triton_lucid_precondition(k_cache, v[:, :, :20], beta = beta[:, :, :20] if use_beta else None, chunk_size = chunk_size)
        outputs = [triton_flash_attention(q[:, :, :20], k_cache, y_cache, causal = True, gqa_mod_layout = gqa_mod_layout)]

        for t in range(20, 36):
            out_step, y_step = triton_lucid_decode(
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

        assert (out_full - torch.cat(outputs, dim = -2)).abs().max().item() < 2e-4

# e2e transformer

def test_triton_talking_heads_lucid_e2e_equivalence():
    torch.manual_seed(8)
    dev = triton_device()

    decoder_kwargs = dict(
        dim = 64,
        depth = 2,
        heads = 4,
        attn_kv_heads = 2,
        rotary_pos_emb = True,
        attn_lucid = True,
        attn_lucid_beta = True,
        attn_lucid_chunk_size = 16,
        attn_pre_talking_heads = True,
        attn_post_talking_heads = True,
        attn_pre_scale_post_talking_heads = True,
        verbose = False
    )

    flash_model = TransformerWrapper(
        num_tokens = 64,
        max_seq_len = 64,
        attn_layers = Decoder(attn_flash = True, **decoder_kwargs)
    ).to(dev)

    eager_model = TransformerWrapper(
        num_tokens = 64,
        max_seq_len = 64,
        attn_layers = Decoder(attn_flash = False, **decoder_kwargs)
    ).to(dev)

    with torch.no_grad():
        for name, param in flash_model.named_parameters():
            if 'talking_heads' in name or 'to_lucid_beta' in name:
                param.normal_(0., 0.3)
        eager_model.load_state_dict(flash_model.state_dict())

    tokens = torch.randint(0, 64, (2, 24), device = dev)
    grad_out = torch.randn(2, 24, 64, device = dev)

    flash_logits = flash_model(tokens)
    flash_logits.backward(grad_out)

    eager_logits = eager_model(tokens)
    eager_logits.backward(grad_out)

    assert (flash_logits - eager_logits).abs().max().item() < 5e-4
    for (name, p_flash), (_, p_eager) in zip(flash_model.named_parameters(), eager_model.named_parameters()):
        assert exists(p_flash.grad) and exists(p_eager.grad), f'missing grad for {name}'
        assert (p_flash.grad - p_eager.grad).abs().max().item() < 1e-3, f'grad mismatch for {name}'

    flash_model.eval()
    eager_model.eval()
    with torch.no_grad():
        full_eager = eager_model(tokens)
        prefix, cache = flash_model(tokens[:, :14], return_intermediates = True)
        steps = [prefix]
        for t in range(14, 24):
            step_logits, cache = flash_model(tokens[:, :t + 1], cache = cache, return_intermediates = True)
            steps.append(step_logits[:, -1:])
        assert (full_eager - torch.cat(steps, dim = 1)).abs().max().item() < 5e-4

def test_triton_alibi_3d_bias_batch_eq_heads():
    torch.manual_seed(14)
    dev = triton_device()

    model_flash = Decoder(dim = 64, depth = 1, heads = 4, alibi_pos_bias = True, attn_softclamp_logits = True, attn_flash = True).to(dev)
    model_eager = Decoder(dim = 64, depth = 1, heads = 4, alibi_pos_bias = True, attn_softclamp_logits = True, attn_flash = False).to(dev)
    model_eager.load_state_dict(model_flash.state_dict())

    x = torch.randn(4, 24, 64, device = dev)
    xf, xe = clone_for_grad(x, x)
    go = torch.randn_like(x)

    of = model_flash(xf)
    of.backward(go)
    oe = model_eager(xe)
    oe.backward(go)

    assert_grads_close((of, xf.grad), (oe, xe.grad), 3e-4)

def test_triton_simple_decoder_usage():
    torch.manual_seed(17)
    dev = triton_device()

    # explicit attn_flash_fn
    dec_triton = Decoder(dim = 64, depth = 1, heads = 4, attn_kv_heads = 2, attn_lucid = True, attn_flash_fn = triton_flash_attention).to(dev)
    dec_eager = Decoder(dim = 64, depth = 1, heads = 4, attn_kv_heads = 2, attn_lucid = True, attn_flash = False).to(dev)
    dec_eager.load_state_dict(dec_triton.state_dict())

    x = torch.randn(2, 20, 64, device = dev)
    xt, xe = clone_for_grad(x, x)
    go = torch.randn_like(x)

    ot = dec_triton(xt)
    ot.backward(go)
    oe = dec_eager(xe)
    oe.backward(go)
    assert_grads_close((ot, xt.grad), (oe, xe.grad), 3e-4)

    # auto attn_flash with input-dependent sinks
    sink_kw = dict(dim = 64, depth = 1, heads = 4, attn_head_learned_sink = True, attn_head_learned_sink_input_dependent = True)
    sink_triton = Decoder(attn_flash = True, **sink_kw).to(dev)
    sink_eager = Decoder(attn_flash = False, **sink_kw).to(dev)
    sink_eager.load_state_dict(sink_triton.state_dict())

    xs1, xs2 = clone_for_grad(x, x)
    os1 = sink_triton(xs1)
    os1.backward(go)
    os2 = sink_eager(xs2)
    os2.backward(go)
    assert_grads_close((os1, xs1.grad), (os2, xs2.grad), 3e-4)

@param('talking', (False, True))
def test_triton_non_broadcast_4d_bias_causal_window_grad(talking):
    torch.manual_seed(15)
    dev = triton_device()

    batch, heads, seq_len, dim, win = 2, 4, 24, 16, 8
    q, k, v = make_qkv(batch, heads, 2, seq_len, dim)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    bias = torch.randn(batch, heads, seq_len, seq_len, device = dev, requires_grad = True)
    bias_ref = bias.detach().clone().requires_grad_(True)
    go = torch.randn_like(q)

    extra = dict(
        pre_talking_heads = talking,
        post_talking_heads = talking,
        pre_scale_post_talking_heads = talking
    )
    fa = Attend(heads = heads, causal = False, flash = False, **extra).to(dev)
    with torch.no_grad():
        for p in fa.parameters():
            p.normal_(0., 0.2)

    pre_w, post_w, ps_w = (
        tuple(w.detach().clone().requires_grad_(True) for w in fa.get_talking_heads_weights())
        if talking else (None, None, None)
    )
    out = triton_flash_attention(
        q, k, v,
        causal = True,
        window_size = win,
        attn_bias = bias,
        gqa_mod_layout = True,
        pre_talking_heads = pre_w,
        post_talking_heads = post_w,
        pre_scale_post_talking_heads = ps_w
    )
    out.backward(go)

    pos = torch.arange(seq_len, device = dev)
    win_mask = (pos[None, :] <= pos[:, None]) & (pos[None, :] >= pos[:, None] - (win - 1))
    ref, _ = fa(q_ref, k_ref, v_ref, mask = rearrange(win_mask, 'i j -> 1 1 i j'), attn_bias = bias_ref)
    ref.backward(go)

    assert_grads_close((out, q.grad, k.grad, v.grad, bias.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad, bias_ref.grad), 3e-4)
    if talking:
        assert_grads_close(
            (pre_w.grad, post_w.grad, ps_w.grad),
            (
                fa.pre_softmax_talking_heads.weight.grad[:, :, 0, 0],
                fa.post_softmax_talking_heads.weight.grad[:, :, 0, 0],
                fa.pre_scale_post_talking_heads.weight.grad[:, :, 0, 0],
            ),
            3e-4
        )
    assert bias.grad[:, :, ~win_mask].abs().max().item() == 0.

def test_triton_talking_heads_dropout_gradcheck_and_h36():
    torch.manual_seed(16)
    dev = triton_device()

    q, k, v = make_qkv(1, 4, 2, 18, 16)
    wp = (0.15 * torch.randn(4, 4, device = dev)).requires_grad_(True)
    wpost = (0.15 * torch.randn(4, 4, device = dev)).requires_grad_(True)
    wps = (0.15 * torch.randn(4, 4, device = dev)).requires_grad_(True)
    sink = torch.randn(4, device = dev, requires_grad = True)
    go = torch.randn_like(q)

    def loss_fn():
        torch.manual_seed(5678)
        o = triton_flash_attention(
            q, k, v,
            causal = True,
            dropout_p = 0.25,
            sink_logits = sink,
            gqa_mod_layout = True,
            pre_talking_heads = wp,
            post_talking_heads = wpost,
            pre_scale_post_talking_heads = wps
        )
        return o * go

    loss_fn().sum().backward()
    assert_fd_close(loss_fn, ((q, (0, 1, 9, 4)), (wp, (2, 1)), (wpost, (1, 3)), (wps, (3, 0)), (sink, (2,))))

    # H = 36 -> H_PAD = 64, R_CHUNK = 2
    q36, k36, v36 = make_qkv(1, 36, 9, 18, 16)
    qr, kr, vr = clone_for_grad(q36, k36, v36)
    go36 = torch.randn_like(q36)

    kw = dict(heads = 36, causal = True, pre_talking_heads = True, post_talking_heads = True, pre_scale_post_talking_heads = True)
    fa = Attend(flash_fn = triton_flash_attention, **kw).to(dev)
    ea = Attend(flash = False, **kw).to(dev)
    with torch.no_grad():
        for pf, pe in zip(fa.parameters(), ea.parameters()):
            pf.normal_(0., 0.1)
            pe.copy_(pf)

    o36, _ = fa(q36, k36, v36)
    o36.backward(go36)
    r36, _ = ea(qr, kr, vr)
    r36.backward(go36)

    assert_grads_close(
        (o36, q36.grad, k36.grad, v36.grad, *(p.grad for p in fa.parameters())),
        (r36, qr.grad, kr.grad, vr.grad, *(p.grad for p in ea.parameters())),
        atol = 3e-4,
        rtol = 1e-4
    )

@param('dtype', (torch.float16, torch.bfloat16))
def test_triton_talking_heads_and_lucid_low_precision(dtype):
    if dtype == torch.bfloat16 and is_triton_interpret():
        pytest.skip('Triton interpreter create_dot does not unpack bfloat16 uint16 storage')

    torch.manual_seed(18)
    dev = triton_device()
    seq_len = 24 if is_triton_interpret() else 128
    atol = DTYPE_TOLS[dtype]

    # talking heads

    q, k, v = make_qkv(2, 8, 4, seq_len, 64, dtype = dtype)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    go = torch.randn_like(q)

    kw = dict(heads = 8, causal = True, pre_talking_heads = True, post_talking_heads = True, pre_scale_post_talking_heads = True)
    fa = Attend(flash_fn = triton_flash_attention, **kw).to(dev, dtype = dtype)
    ea = Attend(flash = False, **kw).to(dev, dtype = dtype)
    with torch.no_grad():
        for pf, pe in zip(fa.parameters(), ea.parameters()):
            pf.normal_(0., 0.1)
            pe.copy_(pf)

    out, _ = fa(q, k, v)
    out.backward(go)
    ref, _ = ea(q_ref, k_ref, v_ref)
    ref.backward(go)

    assert_grads_close(
        (out, q.grad, k.grad, v.grad, *(p.grad for p in fa.parameters())),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad, *(p.grad for p in ea.parameters())),
        atol = atol * 1.5,
        rtol = 1e-1 if dtype == torch.bfloat16 else 5e-2
    )

    # lucid attention

    q, k, v = make_qkv(2, 4, 2, seq_len, 64, dtype = dtype)
    beta = (2. * torch.randn(2, 2, seq_len, device = dev, dtype = dtype).sigmoid()).detach().requires_grad_(True)
    q_ref, k_ref, v_ref, beta_ref = clone_for_grad(q, k, v, beta)
    go = torch.randn_like(q)

    out = triton_lucid_attention(q, k, v, beta = beta, chunk_size = 32, gqa_mod_layout = True)
    out.backward(go)

    precond_ref = lucid_precondition_torch(k_ref, v_ref, beta = beta_ref, scale = 64 ** -0.5, chunk_size = 32)
    ref, _ = Attend(causal = True, flash = False)(q_ref, k_ref, precond_ref)
    ref.backward(go)

    assert_grads_close(
        (out, q.grad, k.grad, v.grad, beta.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad, beta_ref.grad),
        atol = atol * 1.5,
        rtol = 2e-2
    )

@param('dtype', (torch.float32, torch.bfloat16))
def test_triton_lucid_decode_split_k(dtype):
    if is_triton_interpret():
        pytest.skip('Split-K long decode test runs on real GPU')

    torch.manual_seed(19)
    dev = triton_device()
    past_len, steps = 260, 8

    q = torch.randn(2, 8, past_len + steps, 64, device = dev, dtype = dtype)
    k = torch.randn(2, 2, past_len + steps, 64, device = dev, dtype = dtype)
    v = torch.randn(2, 2, past_len + steps, 48, device = dev, dtype = dtype)
    beta = 2. * torch.randn(2, 2, past_len + steps, device = dev, dtype = dtype).sigmoid()

    with torch.no_grad():
        out_full = triton_lucid_attention(q, k, v, beta = beta, chunk_size = 64, gqa_mod_layout = True)
        k_cache = k[:, :, :past_len]
        y_cache = triton_lucid_precondition(k_cache, v[:, :, :past_len], beta = beta[:, :, :past_len], chunk_size = 64)

        for t in range(past_len, past_len + steps):
            out_step, y_step = triton_lucid_decode(
                q[:, :, t : t + 1], k[:, :, t : t + 1], v[:, :, t : t + 1],
                k_cache, y_cache,
                beta_new = beta[:, :, t : t + 1],
                chunk_size = 64,
                gqa_mod_layout = True,
                num_splits = 4
            )
            assert torch.allclose(out_step.float(), out_full[:, :, t : t + 1].float(), atol = DTYPE_TOLS[dtype])
            k_cache = torch.cat((k_cache, k[:, :, t : t + 1]), dim = -2)
            y_cache = torch.cat((y_cache, y_step), dim = -2)

def test_triton_partial_grads_non_contiguous_and_empty_seq():
    torch.manual_seed(20)
    dev = triton_device()

    # partial grads on talking heads (frozen weights)

    q, k, v = make_qkv(1, 4, 2, 20, 16)
    wp = 0.1 * torch.randn(4, 4, device = dev)
    wpost = 0.1 * torch.randn(4, 4, device = dev)
    o = triton_flash_attention(q, k, v, causal = True, gqa_mod_layout = True, pre_talking_heads = wp, post_talking_heads = wpost)
    o.sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v))

    # partial grads on lucid (only beta requires grad)

    k_f = torch.randn(1, 2, 20, 16, device = dev)
    v_f = torch.randn(1, 2, 20, 16, device = dev)
    beta = (2. * torch.randn(1, 2, 20, device = dev).sigmoid()).detach().requires_grad_(True)
    beta_ref = beta.detach().clone().requires_grad_(True)
    go = torch.randn_like(v_f)

    y = triton_lucid_precondition(k_f, v_f, beta = beta)
    y.backward(go)
    y_ref = lucid_precondition_torch(k_f, v_f, beta = beta_ref, scale = 16 ** -0.5)
    y_ref.backward(go)
    assert_grads_close((y, beta.grad), (y_ref, beta_ref.grad), 5e-4)

    # non-contiguous transposed inputs

    qt = torch.randn(2, 24, 4, 16, device = dev).transpose(1, 2).requires_grad_(True)
    kt = torch.randn(2, 24, 2, 16, device = dev).transpose(1, 2).requires_grad_(True)
    vt = torch.randn(2, 24, 2, 16, device = dev).transpose(1, 2).requires_grad_(True)
    triton_flash_attention(qt, kt, vt, causal = True, gqa_mod_layout = True).sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in (qt, kt, vt))

    # empty sequences preserve autograd

    q0, k0, v0 = make_qkv(2, 4, 2, 0, 16)
    out0 = triton_flash_attention(q0, k0, v0, causal = True)
    assert out0.shape == (2, 4, 0, 16)
    out0.sum().backward()
    assert all(exists(t.grad) and t.grad.shape == t.shape for t in (q0, k0, v0))

    y0 = triton_lucid_precondition(k0, v0)
    assert y0.shape == (2, 2, 0, 16)
    y0.sum().backward()

# fused positional embeddings (rotary, pope, inkling rel-proj)

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('rot_dim', (32, 64))
@param('use_xpos', (False, True))
@param('prefix_kv', (0, 4))
def test_triton_flash_fused_rotary(dtype, rot_dim, use_xpos, prefix_kv):
    if dtype == torch.bfloat16 and is_triton_interpret():
        pytest.skip('Triton interpreter create_dot does not unpack bfloat16 uint16 storage')

    from x_transformers.x_transformers import RotaryEmbedding, apply_rotary_to_qk

    torch.manual_seed(21)
    dev = triton_device()
    seq_len = 28 if is_triton_interpret() else 133
    dim_head = 64

    q = torch.randn(2, 4, seq_len, dim_head, device = dev, dtype = dtype, requires_grad = True)
    k = torch.randn(2, 2, seq_len + prefix_kv, dim_head, device = dev, dtype = dtype, requires_grad = True)
    v = torch.randn(2, 2, seq_len + prefix_kv, 48, device = dev, dtype = dtype, requires_grad = True)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    go = torch.randn(2, 4, seq_len, 48, device = dev, dtype = dtype)

    rope = RotaryEmbedding(rot_dim, use_xpos = use_xpos).to(dev)
    rotary_emb = rope(torch.arange(seq_len, device = dev))

    out = triton_flash_attention(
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

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        DTYPE_TOLS[dtype] * 1.5
    )

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('dim_head', (37, 64, 128))
@param('use_bias', (False, True))
@param('prefix_kv', (0, 3))
def test_triton_flash_fused_pope(dtype, dim_head, use_bias, prefix_kv):
    if dtype == torch.bfloat16 and is_triton_interpret():
        pytest.skip('Triton interpreter create_dot does not unpack bfloat16 uint16 storage')
    if dim_head == 128 and is_triton_interpret():
        pytest.skip('Large dim PoPE tested on GPU')

    from x_transformers.x_transformers import PolarEmbedding, apply_polar_to_qk

    torch.manual_seed(22)
    dev = triton_device()
    seq_len = 24 if is_triton_interpret() else 97

    q = torch.randn(2, 4, seq_len, dim_head, device = dev, dtype = dtype, requires_grad = True)
    k = torch.randn(2, 2, seq_len + prefix_kv, dim_head, device = dev, dtype = dtype, requires_grad = True)
    v = torch.randn(2, 2, seq_len + prefix_kv, 48, device = dev, dtype = dtype, requires_grad = True)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    go = torch.randn(2, 4, seq_len, 48, device = dev, dtype = dtype)

    pope_mod = PolarEmbedding(dim_head, heads = 4, bias_uniform_init = True).to(dev)
    freqs, bias_param = pope_mod(torch.arange(seq_len, device = dev))
    bias = bias_param.detach().clone().requires_grad_(True) if use_bias else None
    bias_ref = bias.detach().clone().requires_grad_(True) if use_bias else None

    out = triton_flash_attention(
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

    tol = DTYPE_TOLS[dtype] * 2.0
    rtol = 5e-2 if dtype != torch.float32 else 1e-4
    assert_grads_close((out, q.grad, k.grad, v.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad), tol, rtol = rtol)
    if use_bias:
        assert_grads_close((bias.grad,), (bias_ref.grad,), tol * 4., rtol = rtol)

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('prefix_kv', (0, 4))
@param('with_pope', (False, True))
def test_triton_flash_fused_rel_proj_inkling(dtype, prefix_kv, with_pope):
    if dtype == torch.bfloat16 and is_triton_interpret():
        pytest.skip('Triton interpreter create_dot does not unpack bfloat16 uint16 storage')

    from x_transformers.x_transformers import PolarEmbedding, RelativeProjPositionalBias, apply_polar_to_qk

    torch.manual_seed(23)
    dev = triton_device()
    seq_len = 28 if is_triton_interpret() else 140
    dim_head, num_basis, max_dist = 64, 16, 64

    q = torch.randn(2, 4, seq_len, dim_head, device = dev, dtype = dtype, requires_grad = True)
    k = torch.randn(2, 2, seq_len + prefix_kv, dim_head, device = dev, dtype = dtype, requires_grad = True)
    v = torch.randn(2, 2, seq_len + prefix_kv, dim_head, device = dev, dtype = dtype, requires_grad = True)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    go = torch.randn_like(q)

    rel_mod = RelativeProjPositionalBias(dim = 64, heads = 4, num_distance_basis = num_basis, max_dist = max_dist).to(dev)
    x_in = torch.randn(2, seq_len, 64, device = dev)
    w = rel_mod.to_distance_weights(x_in).detach().to(dtype).requires_grad_(True)
    bank = rel_mod.distance_bank.detach().clone().to(dtype).requires_grad_(True)
    w_ref, bank_ref = clone_for_grad(w, bank)

    pope_emb = None
    bias_ref = None
    if with_pope:
        pope_mod = PolarEmbedding(dim_head, heads = 4, bias_uniform_init = True).to(dev)
        freqs, bias_p = pope_mod(torch.arange(seq_len, device = dev))
        bias = bias_p.detach().clone().requires_grad_(True)
        bias_ref = bias.detach().clone().requires_grad_(True)
        pope_emb = (freqs, bias)

    out = triton_flash_attention(
        q, k, v,
        causal = True,
        gqa_mod_layout = True,
        polar_pos_emb = pope_emb,
        rel_proj_pos_bias = (w, bank),
        pos_emb_prefix_kv = prefix_kv
    )
    out.backward(go)

    pos_q = torch.arange(seq_len, device = dev)[:, None]
    pos_k = torch.arange(seq_len, device = dev)[None, :]
    rel_dist = pos_q - pos_k
    valid = (rel_dist >= 0) & (rel_dist < max_dist)
    curves = torch.einsum('b h n r, r d -> b h n d', w_ref.float(), bank_ref.float())
    bias_mat = curves.gather(-1, rel_dist.clamp(0, max_dist - 1).expand(2, 4, seq_len, seq_len)).masked_fill(~valid, 0.)
    if prefix_kv > 0:
        bias_mat = torch.nn.functional.pad(bias_mat, (prefix_kv, 0), value = 0.)

    qr_in, kr_in = apply_polar_to_qk(q_ref, k_ref, (freqs, bias_ref), prefix_kv = prefix_kv) if with_pope else (q_ref, k_ref)
    ref, _ = Attend(causal = True, flash = False, scale = dim_head ** -0.5)(qr_in, kr_in, v_ref, attn_bias = bias_mat.to(dtype))
    ref.backward(go)

    tol = DTYPE_TOLS[dtype] * 2.0
    rtol = 5e-2 if dtype != torch.float32 else 1e-4
    assert_grads_close((out, q.grad, k.grad, v.grad, w.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad, w_ref.grad), tol, rtol = rtol)
    assert_grads_close((bank.grad,), (bank_ref.grad,), tol * 4., rtol = 1e-1 if dtype == torch.bfloat16 else rtol)
    if with_pope:
        assert_grads_close((pope_emb[1].grad,), (bias_ref.grad,), tol * 4., rtol = rtol)

@param('mode', ('rotary', 'pope', 'rel_proj', 'pope_rel_proj', 'lucid_rel_proj'))
@param('num_mem_kv', (0, 4))
def test_triton_flash_e2e_fused_pos_emb_equivalence(mode, num_mem_kv, monkeypatch):
    import x_transformers.x_transformers as xt

    if is_triton_interpret():
        pytest.skip('E2E fused pos-emb transformer test runs on real GPU')
    if mode == 'lucid_rel_proj' and num_mem_kv > 0:
        pytest.skip('LUCID cached decode does not support num_mem_kv > 0')

    torch.manual_seed(26)
    dev = triton_device()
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
    ).to(dev)

    eager_model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 128,
        attn_layers = Decoder(attn_flash = False, **decoder_kwargs)
    ).to(dev)

    with torch.no_grad():
        for name, param in flash_model.named_parameters():
            if 'learned_bias' in name or 'distance_bank' in name:
                param.uniform_(-1.0, 0.0)
        eager_model.load_state_dict(flash_model.state_dict())

    tokens = torch.randint(0, 128, (2, 48), device = dev)
    grad_out = torch.randn(2, 48, 128, device = dev)

    # prove flash_model actually fuses instead of calling eager pos-emb ops
    with monkeypatch.context() as mp:
        def forbid(name):
            def _boom(*args, **kwargs):
                raise AssertionError(f'{name} should have been fused into triton_flash_attention')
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
        assert (full_eager - torch.cat(steps, dim = 1)).abs().max().item() < 5e-4

def test_triton_flash_pos_emb_compat_amp_mqa_zero_kv_cross_and_cpu():
    if is_triton_interpret():
        pytest.skip('Compat suite runs on real GPU')

    from x_transformers import CrossAttender

    torch.manual_seed(27)
    dev = triton_device()
    tokens = torch.randint(0, 64, (2, 32), device = dev)

    # AMP autocast bf16 with PoPE + Inkling
    amp_model = TransformerWrapper(
        num_tokens = 64, max_seq_len = 64,
        attn_layers = Decoder(dim = 128, depth = 1, heads = 4, attn_kv_heads = 2, attn_flash = True, polar_pos_emb = True, attn_use_rel_proj_pos_bias = True)
    ).to(dev)
    with torch.autocast(dev.type, dtype = torch.bfloat16):
        amp_model(tokens).float().mean().backward()
    assert all(exists(p.grad) and torch.isfinite(p.grad).all() for p in amp_model.parameters())

    # MQA (attn_one_kv_head = True) with PoPE + Inkling
    mqa_kw = dict(dim = 128, depth = 1, heads = 4, attn_one_kv_head = True, polar_pos_emb = True, attn_use_rel_proj_pos_bias = True, verbose = False)
    mqa_f = TransformerWrapper(num_tokens = 64, max_seq_len = 64, attn_layers = Decoder(attn_flash = True, **mqa_kw)).to(dev)
    mqa_e = TransformerWrapper(num_tokens = 64, max_seq_len = 64, attn_layers = Decoder(attn_flash = False, **mqa_kw)).to(dev)
    mqa_e.load_state_dict(mqa_f.state_dict())
    go = torch.randn(2, 32, 64, device = dev)
    of, oe = mqa_f(tokens), mqa_e(tokens)
    of.backward(go); oe.backward(go)
    assert (of - oe).abs().max().item() < 5e-4

    # add_zero_kv with Rotary + Inkling (fused) and with PoPE (seamless fallback)
    for use_pope in (False, True):
        zkv_kw = dict(
            dim = 128, depth = 1, heads = 4, attn_add_zero_kv = True,
            rotary_pos_emb = not use_pope, polar_pos_emb = use_pope,
            attn_use_rel_proj_pos_bias = True, verbose = False
        )
        zf = TransformerWrapper(num_tokens = 64, max_seq_len = 64, attn_layers = Decoder(attn_flash = True, **zkv_kw)).to(dev)
        ze = TransformerWrapper(num_tokens = 64, max_seq_len = 64, attn_layers = Decoder(attn_flash = False, **zkv_kw)).to(dev)
        ze.load_state_dict(zf.state_dict())
        o_zf, o_ze = zf(tokens), ze(tokens)
        o_zf.backward(go); o_ze.backward(go)
        assert (o_zf - o_ze).abs().max().item() < 5e-4

    # cross-attention with rotary_pos_emb + flash
    x_q = torch.randn(2, 24, 128, device = dev)
    x_ctx = torch.randn(2, 36, 128, device = dev)
    ca_f = CrossAttender(dim = 128, depth = 1, heads = 4, rotary_pos_emb = True, attn_flash = True).to(dev)
    ca_e = CrossAttender(dim = 128, depth = 1, heads = 4, rotary_pos_emb = True, attn_flash = False).to(dev)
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
def test_triton_flash_cached_inference_past_max_seq_len(cfg):
    if is_triton_interpret():
        pytest.skip('Inference suite runs on real GPU')

    from x_transformers.autoregressive_wrapper import AutoregressiveWrapper

    dev = triton_device()
    torch.manual_seed(31)
    max_seq_len = 32
    base_kw = dict(dim = 64, depth = 2, heads = 4, verbose = False, **cfg)

    m_flash = AutoregressiveWrapper(
        TransformerWrapper(num_tokens = 64, max_seq_len = max_seq_len, attn_layers = Decoder(attn_flash = True, **base_kw))
    ).to(dev).eval()
    m_eager = AutoregressiveWrapper(
        TransformerWrapper(num_tokens = 64, max_seq_len = max_seq_len, attn_layers = Decoder(attn_flash = False, **base_kw))
    ).to(dev).eval()
    m_eager.load_state_dict(m_flash.state_dict())

    prompt = torch.randint(0, 64, (2, max_seq_len), device = dev)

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
        p_var = [torch.randint(0, 64, (12,), device = dev), torch.randint(0, 64, (20,), device = dev)]
        assert torch.equal(
            m_flash.generate(p_var, 16, temperature = 0., cache_kv = True),
            m_eager.generate(p_var, 16, temperature = 0., cache_kv = True)
        )

def test_triton_sm80_bf16_ptx_compilation():
    if not HAS_TRITON:
        pytest.skip('triton not installed')

    import subprocess
    import sys

    code = (
        "from triton.backends.compiler import GPUTarget\n"
        "from triton.compiler import ASTSource, compile as triton_compile\n"
        "import x_transformers.attend.triton_flash as tf\n"
        "sig = {\n"
        "    'Q_ptr': '*bf16', 'K_ptr': '*bf16', 'V_ptr': '*bf16', 'O_ptr': '*bf16', 'L_ptr': '*fp32',\n"
        "    'Mask_ptr': '*u8', 'Bias_ptr': '*fp32', 'Sink_ptr': '*fp32', 'CogMask_ptr': '*u8',\n"
        "    'PosQ0_ptr': '*fp32', 'PosQ1_ptr': '*fp32', 'PosK0_ptr': '*fp32', 'PosK1_ptr': '*fp32',\n"
        "    'RelW_ptr': '*fp32', 'RelBank_ptr': '*fp32', 'Curv_ptr': '*fp32',\n"
        "    'QSpan_ptr': '*i32', 'KSpan_ptr': '*i32', 'QBiasId_ptr': '*i32',\n"
        "    'N_q': 'i32', 'N_k': 'i32', 'H_q': 'i32', 'H_kv': 'i32',\n"
        "    'q_sb': 'i64', 'q_sh': 'i64', 'q_sn': 'i64',\n"
        "    'k_sb': 'i64', 'k_sh': 'i64', 'k_sn': 'i64',\n"
        "    'v_sb': 'i64', 'v_sh': 'i64', 'v_sn': 'i64',\n"
        "    'scale': 'fp32', 'softclamp': 'fp32', 'inv_softclamp': 'fp32', 'window_size': 'i32',\n"
        "    'mask_sb': 'i64', 'mask_sh': 'i64', 'mask_sq': 'i64',\n"
        "    'bias_sb': 'i64', 'bias_sh': 'i64', 'bias_sq': 'i64',\n"
        "    'dropout_p': 'fp32', 'inv_keep_prob': 'fp32', 'rng_seed': 'i32',\n"
        "    'pos_q_sb': 'i64', 'pos_k_sb': 'i64', 'rel_max_dist': 'i32', 'prefix_kv': 'i32', 'pos_max_past': 'i32',\n"
        "    'span_q_sb': 'i64', 'span_k_sb': 'i64', 'bias_id_q_sb': 'i64', 'curv_scalar': 'fp32',\n"
        "}\n"
        "for extra in (\n"
        "    dict(COG_MODE = 0, HAS_ROTARY = False, HAS_POPE = False, HAS_POPE_BIAS = False, HAS_REL_PROJ = False, REL_R = 1, SCORE_MODE = 0, CURV_IS_TENSOR = False, CURV_PER_HEAD = False),\n"
        "    dict(COG_MODE = 1, HAS_ROTARY = True,  HAS_POPE = False, HAS_POPE_BIAS = False, HAS_REL_PROJ = False, REL_R = 1, SCORE_MODE = 1, CURV_IS_TENSOR = False, CURV_PER_HEAD = False),\n"
        "    dict(COG_MODE = 2, HAS_ROTARY = False, HAS_POPE = True,  HAS_POPE_BIAS = True,  HAS_REL_PROJ = True,  REL_R = 16, SCORE_MODE = 2, CURV_IS_TENSOR = True, CURV_PER_HEAD = True),\n"
        "):\n"
        "    c = triton_compile(ASTSource(fn = tf._flash_fwd_kernel, signature = sig, constexprs = dict(\n"
        "        D_QK = 64, D_V = 64, D_QK_PAD = 64, D_V_PAD = 64, BLOCK_M = 64, BLOCK_N = 32,\n"
        "        HAS_CAUSAL = True, HAS_WINDOW = False, HAS_KEY_MASK = False, HAS_FULL_MASK = False,\n"
        "        HAS_BIAS = False, HAS_SOFTCLAMP = False, HAS_SINK = False, SINK_PER_QUERY = False,\n"
        "        HAS_DUAL_ROTARY = False, HAS_DUAL_POPE = False, HAS_POPE_INTER_BIAS = False,\n"
        "        POPE_INTRA_BIAS_MODE = 0, NUM_INTRA_BIASES = 1, HAS_POS_CUTOFF = False, HAS_QK_POS_CUTOFF = False,\n"
        "        HAS_DROPOUT = False, GQA_MOD_LAYOUT = True, **extra,\n"
        "    )), target = GPUTarget('cuda', 80, 32))\n"
        "    ptx = c.asm.get('ptx', '')\n"
        "    cubin = c.asm.get('cubin', b'')\n"
        "    assert 'mma.sync.aligned' in ptx and 'bf16' in ptx\n"
        "    assert len(cubin) > 0\n"
        "    assert c.metadata.shared <= 98304\n"
    )
    env = dict(os.environ, TRITON_INTERPRET = '0')
    res = subprocess.run([sys.executable, '-c', code], env = env, capture_output = True, text = True)
    assert res.returncode == 0, f'SM80 bf16 PTX compilation failed:\n{res.stderr}'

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
def test_triton_flash_euclidean_and_minkowski_dtypes(score_kind, dtype, causal):
    if dtype == torch.bfloat16 and is_triton_interpret():
        pytest.skip('Triton interpreter does not unpack bfloat16 uint16 storage')

    torch.manual_seed(40)
    dev = triton_device()
    seq_len = 35 if is_triton_interpret() else 97

    q, k, v = make_qkv(2, 4, 2, seq_len, 64, dtype = dtype)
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
        raw_c = torch.tensor(-0.3, device = dev, dtype = torch.float32, requires_grad = True)
        raw_c_ref = raw_c.detach().clone().requires_grad_(True)
        curv = torch.nn.functional.softplus(raw_c)
        curv_ref = torch.nn.functional.softplus(raw_c_ref)
    else:
        raw_c = torch.tensor([-2.0, -0.2, 0.5, 1.5], device = dev, dtype = torch.float32, requires_grad = True)
        raw_c_ref = raw_c.detach().clone().requires_grad_(True)
        curv = torch.nn.functional.softplus(raw_c)
        curv_ref = torch.nn.functional.softplus(raw_c_ref)

    out, _ = Attend(causal = causal, l2_distance = l2_distance, l2_distance_antipodal = l2_distance_antipodal, flash = True)(q, k, v, minkowski_curvature = curv, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal)
    out.backward(grad_out)

    ref, _ = Attend(causal = causal, l2_distance = l2_distance, l2_distance_antipodal = l2_distance_antipodal, flash = False)(q_ref, k_ref, v_ref, minkowski_curvature = curv_ref, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal)
    ref.backward(grad_out.float())

    tol = DTYPE_TOLS[dtype]
    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        tol,
        rtol = 1e-2 if dtype != torch.float32 else 0.
    )

    if exists(raw_c):
        assert_grads_close((raw_c.grad,), (raw_c_ref.grad,), tol * 4., rtol = 2e-2 if dtype != torch.float32 else 1e-3)

@param('score_kind', ('euclidean', 'antipodal_euclidean', 'minkowski', 'geodesic_minkowski', 'antipodal_minkowski'))
@param('shape_cfg', (
    (4, 1, 64, 64, 64, 64),    # MQA
    (4, 2, 40, 73, 7, 15),     # cross-attn + tiny non-pow2 dims
    (4, 2, 40, 73, 37, 51),    # cross-attn + odd non-square dims
    (4, 2, 96, 96, 128, 128),  # dim = 128
    (4, 2, 64, 64, 256, 256),  # dim = 256
    (4, 2, 0, 16, 64, 64),     # empty q
    (4, 2, 16, 0, 64, 64),     # empty k
))
def test_triton_flash_euclidean_and_minkowski_shapes(score_kind, shape_cfg):
    torch.manual_seed(41)
    dev = triton_device()
    heads, kv_heads, q_len, k_len, dim_qk, dim_v = shape_cfg
    l2_distance = score_kind == 'euclidean'
    l2_distance_antipodal = score_kind == 'antipodal_euclidean'
    minkowski_geodesic = score_kind == 'geodesic_minkowski'
    minkowski_antipodal = score_kind == 'antipodal_minkowski'

    q = torch.randn(2, heads, q_len, dim_qk, device = dev, requires_grad = True)
    k = torch.randn(2, kv_heads, k_len, dim_qk, device = dev, requires_grad = True)
    v = torch.randn(2, kv_heads, k_len, dim_v, device = dev, requires_grad = True)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn(2, heads, q_len, dim_v, device = dev)

    raw_c = raw_c_ref = curv = curv_ref = None
    if score_kind in ('minkowski', 'geodesic_minkowski', 'antipodal_minkowski'):
        raw_c = torch.linspace(-1.5, 1.0, heads, device = dev, requires_grad = True)
        raw_c_ref = raw_c.detach().clone().requires_grad_(True)
        curv = torch.nn.functional.softplus(raw_c)
        curv_ref = torch.nn.functional.softplus(raw_c_ref)

    out = triton_flash_attention(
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

    assert_grads_close(
        (out, q.grad, k.grad, v.grad),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad),
        2e-4
    )
    if exists(raw_c):
        assert_grads_close((raw_c.grad,), (raw_c_ref.grad,), 5e-4, rtol = 1e-3)

def test_triton_flash_minkowski_zero_curvature_matches_euclidean():
    torch.manual_seed(42)
    dev = triton_device()

    q, k, v = make_qkv(2, 4, 2, 80, 64)
    q2, k2, v2 = clone_for_grad(q, k, v)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    scale = 64 ** -0.5
    c_zero = torch.zeros(4, device = dev, requires_grad = True)
    c_zero_ref = torch.zeros(4, device = dev, requires_grad = True)

    out_e = triton_flash_attention(q, k, v, causal = True, scale = scale, gqa_mod_layout = True, l2_distance = True)
    out_e.backward(grad_out)

    out_m = triton_flash_attention(q2, k2, v2, causal = True, scale = 2. * scale, gqa_mod_layout = True, minkowski_curvature = c_zero)
    out_m.backward(grad_out)

    ref_m, _ = Attend(causal = True, scale = 2. * scale, flash = False)(q_ref, k_ref, v_ref, minkowski_curvature = c_zero_ref)
    ref_m.backward(grad_out)

    assert_grads_close((out_m, q2.grad, k2.grad, v2.grad), (out_e, q.grad, k.grad, v.grad), 1e-5)
    assert_grads_close((c_zero.grad,), (c_zero_ref.grad,), 2e-4, rtol = 1e-3)

    # geodesic & antipodal geodesic at c = 0 also have exact finite curvature gradients
    for mink_kw in (dict(minkowski_geodesic = True), dict(minkowski_antipodal = True)):
        qf, kf, vf = clone_for_grad(q, k, v)
        qr, kr, vr = clone_for_grad(q, k, v)
        cf = torch.zeros(4, device = dev, requires_grad = True)
        cr = torch.zeros(4, device = dev, requires_grad = True)

        out_f = triton_flash_attention(qf, kf, vf, causal = True, gqa_mod_layout = True, minkowski_curvature = cf, **mink_kw)
        out_f.backward(grad_out)

        out_r, _ = Attend(causal = True, flash = False)(qr, kr, vr, minkowski_curvature = cr, **mink_kw)
        out_r.backward(grad_out)

        assert_grads_close((out_f, qf.grad, kf.grad, vf.grad), (out_r, qr.grad, kr.grad, vr.grad), 2e-4)
        assert_grads_close((cf.grad,), (cr.grad,), 5e-4, rtol = 2e-3)

@param('score_kind', ('euclidean', 'antipodal_euclidean', 'minkowski', 'geodesic_minkowski', 'antipodal_minkowski'))
@param('feature_cfg', ('mask_sink_clamp_bias', 'window_4d_mask', 'dropout_fd', 'talking_heads', 'talking_heads_dropout_fd', 'rotary_xpos', 'pope_rel_proj'))
def test_triton_flash_euclidean_and_minkowski_features(score_kind, feature_cfg):
    from x_transformers.x_transformers import RotaryEmbedding, PolarEmbedding, RelativeProjPositionalBias, apply_rotary_to_qk, apply_polar_to_qk

    torch.manual_seed(43)
    dev = triton_device()
    b, h, kvh, n, d = (1, 4, 2, 32, 32) if 'fd' in feature_cfg else (2, 4, 2, 64, 64)
    q, k, v = make_qkv(b, h, kvh, n, d)
    q_ref, k_ref, v_ref = clone_for_grad(q, k, v)
    grad_out = torch.randn_like(q)

    l2_distance = score_kind == 'euclidean'
    l2_distance_antipodal = score_kind == 'antipodal_euclidean'
    minkowski_geodesic = score_kind == 'geodesic_minkowski'
    minkowski_antipodal = score_kind == 'antipodal_minkowski'
    raw_c = raw_c_ref = curv = curv_ref = None
    if score_kind in ('minkowski', 'geodesic_minkowski', 'antipodal_minkowski'):
        raw_c = torch.tensor([-1.2, 0.0, 0.7, 1.8], device = dev, requires_grad = True)
        raw_c_ref = raw_c.detach().clone().requires_grad_(True)
        curv = torch.nn.functional.softplus(raw_c)
        curv_ref = torch.nn.functional.softplus(raw_c_ref)

    if feature_cfg == 'mask_sink_clamp_bias':
        mask = torch.ones(b, n, device = dev, dtype = torch.bool)
        mask[0, 40:] = False
        mask[1, :] = False
        sink = torch.randn(b, h, n, device = dev, requires_grad = True)
        sink_ref = sink.detach().clone().requires_grad_(True)
        bias = torch.randn(1, h, n, n, device = dev, requires_grad = True)
        bias_ref = bias.detach().clone().requires_grad_(True)

        out = triton_flash_attention(
            q, k, v,
            causal = True,
            key_mask = mask,
            attn_bias = bias,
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
            q_ref, k_ref, v_ref, mask = mask, attn_bias = bias_ref, sink_logits = sink_ref, minkowski_curvature = curv_ref, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal
        )
        ref.backward(grad_out)

        assert_grads_close(
            (out, q.grad, k.grad, v.grad, sink.grad, bias.grad),
            (ref, q_ref.grad, k_ref.grad, v_ref.grad, sink_ref.grad, bias_ref.grad),
            3e-4, rtol = 1e-3
        )

    elif feature_cfg == 'window_4d_mask':
        pos = torch.arange(n, device = dev)
        win_mask = (pos[None, :] <= pos[:, None]) & (pos[None, :] >= pos[:, None] - 23)
        m4 = torch.rand(b, h, n, n, device = dev) > 0.25
        m4[:, :, :, 0] = True

        out = triton_flash_attention(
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

        assert_grads_close((out, q.grad, k.grad, v.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad), 2e-4)

    elif feature_cfg in ('dropout_fd', 'talking_heads_dropout_fd'):
        th_kwargs = {}
        if feature_cfg == 'talking_heads_dropout_fd':
            w_pre = (torch.eye(h, device = dev) + 0.1 * torch.randn(h, h, device = dev)).requires_grad_(True)
            w_post = (torch.eye(h, device = dev) + 0.1 * torch.randn(h, h, device = dev)).requires_grad_(True)
            th_kwargs = dict(pre_talking_heads = w_pre, post_talking_heads = w_post)

        def loss_fn():
            torch.manual_seed(999)
            c_val = torch.nn.functional.softplus(raw_c) if exists(raw_c) else None
            o = triton_flash_attention(
                q, k, v,
                causal = True,
                dropout_p = 0.25,
                gqa_mod_layout = True,
                l2_distance = l2_distance,
                l2_distance_antipodal = l2_distance_antipodal,
                minkowski_curvature = c_val,
                minkowski_geodesic = minkowski_geodesic,
                minkowski_antipodal = minkowski_antipodal,
                **th_kwargs
            )
            return o * grad_out

        loss_fn().sum().backward()
        checks = [(q, (0, 1, 5, 3)), (k, (0, 1, 4, 7)), (v, (0, 0, 2, 5))]
        if exists(raw_c):
            checks.extend([(raw_c, (0,)), (raw_c, (2,))])
        assert_fd_close(loss_fn, checks, eps = 2e-3, tol = 5e-3)
        return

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
        flash_attend = Attend(flash_fn = triton_flash_attention, **kw).to(dev)
        eager_attend = Attend(flash = False, **kw).to(dev)
        with torch.no_grad():
            for p in flash_attend.parameters():
                p.normal_(0., 0.2)
            eager_attend.load_state_dict(flash_attend.state_dict())

        bias = torch.randn(1, h, n, n, device = dev, requires_grad = True)
        bias_ref = bias.detach().clone().requires_grad_(True)

        out, _ = flash_attend(q, k, v, attn_bias = bias, minkowski_curvature = curv, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal)
        out.backward(grad_out)

        ref, _ = eager_attend(q_ref, k_ref, v_ref, attn_bias = bias_ref, minkowski_curvature = curv_ref, minkowski_geodesic = minkowski_geodesic, minkowski_antipodal = minkowski_antipodal)
        ref.backward(grad_out)

        assert_grads_close((out, q.grad, k.grad, v.grad, bias.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad, bias_ref.grad), 3e-4, rtol = 1e-3)
        for pf, pe in zip(flash_attend.parameters(), eager_attend.parameters()):
            assert_grads_close((pf.grad,), (pe.grad,), 3e-4, rtol = 1e-3)

    elif feature_cfg == 'rotary_xpos':
        rope = RotaryEmbedding(d, use_xpos = True).to(dev)
        rotary_emb = rope.forward_from_seq_len(n)

        out = triton_flash_attention(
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

        assert_grads_close((out, q.grad, k.grad, v.grad), (ref, q_ref.grad, k_ref.grad, v_ref.grad), 3e-4, rtol = 1e-3)

    else:  # pope_rel_proj
        pope = PolarEmbedding(d, heads = h).to(dev)
        pope_ref = PolarEmbedding(d, heads = h).to(dev)
        with torch.no_grad():
            pope.learned_bias.uniform_(-1.0, 0.0)
            pope_ref.load_state_dict(pope.state_dict())

        rel_proj = RelativeProjPositionalBias(dim = 32, heads = h, num_distance_basis = 8, max_dist = n).to(dev)
        rel_proj_ref = RelativeProjPositionalBias(dim = 32, heads = h, num_distance_basis = 8, max_dist = n).to(dev)
        with torch.no_grad():
            rel_proj.distance_bank.normal_(0., 0.2)
            rel_proj_ref.load_state_dict(rel_proj.state_dict())

        x_in = torch.randn(b, n, 32, device = dev)
        rel_w = rel_proj.to_distance_weights(x_in)
        pos = torch.arange(n, device = dev)
        polar_emb = pope(pos)

        out = triton_flash_attention(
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

        assert_grads_close(
            (out, q.grad, k.grad, v.grad, pope.learned_bias.grad, rel_proj.distance_bank.grad),
            (ref, q_ref.grad, k_ref.grad, v_ref.grad, pope_ref.learned_bias.grad, rel_proj_ref.distance_bank.grad),
            3e-4, rtol = 1e-3
        )

    if exists(raw_c):
        assert_grads_close((raw_c.grad,), (raw_c_ref.grad,), 5e-4, rtol = 2e-3)

@param('mode', ('l2_rotary', 'l2_pope', 'antipodal_rotary', 'antipodal_pope', 'minkowski_rotary', 'minkowski_pope_rel_proj', 'geodesic_minkowski_rotary', 'geodesic_minkowski_pope_rel_proj', 'antipodal_minkowski_rotary', 'antipodal_minkowski_pope_rel_proj'))
def test_triton_flash_e2e_euclidean_and_hyperbolic(mode, monkeypatch):
    if is_triton_interpret():
        pytest.skip('E2E suite runs on real GPU')

    import x_transformers.x_transformers as xt

    torch.manual_seed(44)
    dev = triton_device()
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
    ).to(dev)

    eager_model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 128,
        attn_layers = Decoder(attn_flash = False, **decoder_kwargs)
    ).to(dev)

    with torch.no_grad():
        for name, param in flash_model.named_parameters():
            if 'raw_curvature' in name:
                param.copy_(torch.linspace(-1.0, 1.0, param.numel(), device = dev))
            elif 'learned_bias' in name or 'distance_bank' in name:
                param.uniform_(-0.5, 0.5)
        eager_model.load_state_dict(flash_model.state_dict())

    tokens = torch.randint(0, 128, (2, 48), device = dev)
    grad_out = torch.randn(2, 48, 128, device = dev)

    with monkeypatch.context() as mp:
        def forbid(name):
            def _boom(*args, **kwargs):
                raise AssertionError(f'{name} should have been fused into triton_flash_attention')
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
        assert (full_eager - torch.cat(steps, dim = 1)).abs().max().item() < 5e-4

@param('drop_first', (False, True))
def test_triton_flash_causal_self_kv_mask(drop_first, monkeypatch):
    if is_triton_interpret():
        pytest.skip('E2E suite runs on real GPU')

    import x_transformers.attend.attend as attend_mod

    torch.manual_seed(0)
    dev = triton_device()

    q = torch.randn(2, 4, 65, 64, device = dev, requires_grad = True)
    k = torch.randn(2, 2, 65, 64, device = dev, requires_grad = True)
    v = torch.randn(2, 2, 65, 64, device = dev, requires_grad = True)

    kv_mask = torch.rand(2, 65, device = dev) > 0.3
    kv_mask[0, :5] = not drop_first
    kv_mask[1, 0] = True

    out = triton_flash_attention(q, k, v, causal = True, key_mask = kv_mask, gqa_mod_layout = True)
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
    orig_fn = attend_mod.triton_flash_attention
    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_fn(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(attend_mod, 'triton_flash_attention', spy)
        flash_out = flash_model(tokens, self_attn_kv_mask = self_kv_mask)
        flash_out.backward(g)

    assert calls == 2
    eager_out = eager_model(tokens, self_attn_kv_mask = self_kv_mask)
    eager_out.backward(g)

    assert (flash_out - eager_out).abs().max().item() < 5e-4
    for (_, p_f), (_, p_e) in zip(flash_model.named_parameters(), eager_model.named_parameters()):
        assert torch.allclose(p_f.grad, p_e.grad, atol = 1e-3, rtol = 2e-3)

@param('cog_signed', (True, [0, 3]))
@param('talking', (False, True))
def test_triton_flash_cog_signed(cog_signed, talking):
    torch.manual_seed(0)
    dev = triton_device()
    seq_len = 20 if is_triton_interpret() else 64
    q, k, v = make_qkv(2, 4, 2, seq_len, 32)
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
    a_tri = Attend(flash_fn = triton_flash_attention, **attend_kwargs).to(dev)
    a_ref = Attend(flash = False, **attend_kwargs).to(dev)
    with torch.no_grad():
        for p in a_tri.parameters():
            p.uniform_(-0.5, 0.5)
    a_ref.load_state_dict(a_tri.state_dict())

    out, _ = a_tri(q, k, v)
    out.backward(grad_out)
    ref, _ = a_ref(q_ref, k_ref, v_ref)
    ref.backward(grad_out)

    assert_grads_close(
        (out, q.grad, k.grad, v.grad, *(p.grad for p in a_tri.parameters())),
        (ref, q_ref.grad, k_ref.grad, v_ref.grad, *(p.grad for p in a_ref.parameters())),
        2e-4
    )

def test_triton_flash_cog_signed_e2e(monkeypatch):
    import x_transformers.attend.attend as attend_mod

    torch.manual_seed(0)
    dev = triton_device()
    dec_kwargs = dict(
        dim = 64,
        depth = 2,
        heads = 4,
        attn_kv_heads = 2,
        rotary_pos_emb = True,
        attn_head_learned_sink = True,
        attn_cog_signed = (True, [0, 2]),
    )

    flash_model = TransformerWrapper(num_tokens = 32, max_seq_len = 32, attn_layers = Decoder(attn_flash = True, **dec_kwargs)).to(dev)
    eager_model = TransformerWrapper(num_tokens = 32, max_seq_len = 32, attn_layers = Decoder(attn_flash = False, **dec_kwargs)).to(dev)
    eager_model.load_state_dict(flash_model.state_dict())

    tokens = torch.randint(0, 32, (2, 18), device = dev)
    grad_out = torch.randn(2, 18, 32, device = dev)

    calls = 0
    orig_fn = attend_mod.triton_flash_attention
    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_fn(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(attend_mod, 'triton_flash_attention', spy)
        flash_logits = flash_model(tokens)
        flash_logits.backward(grad_out)

    assert calls == 2

    eager_logits = eager_model(tokens)
    eager_logits.backward(grad_out)

    assert (flash_logits - eager_logits).abs().max().item() < 5e-4
    for (_, p_f), (_, p_e) in zip(flash_model.named_parameters(), eager_model.named_parameters()):
        assert torch.allclose(p_f.grad, p_e.grad, atol = 1e-3, rtol = 2e-3)

@param('packed', (False, True))
def test_triton_flash_projection_views(packed):
    torch.manual_seed(0)
    device = triton_device()
    if packed:
        qkv = torch.randn(2, 37, 3, 4, 32, device = device)
        views = [t.transpose(1, 2) for t in qkv.unbind(dim = 2)]
    else:
        views = [torch.randn(2, 37, h, d, device = device).transpose(1, 2) for h, d in ((4, 32), (2, 32), (2, 48))]

    inputs = [t.requires_grad_() for t in views]
    dense = [t.detach().contiguous().requires_grad_() for t in views]
    out = triton_flash_attention(*inputs, causal = True)
    ref = triton_flash_attention(*dense, causal = True)
    grad = torch.randn_like(out)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(torch.autograd.grad(out, inputs, grad), torch.autograd.grad(ref, dense, grad))
