import pytest
param = pytest.mark.parametrize

import torch
from torch import nn

from x_transformers import (
    DSConvConditioner,
    Decoder,
    FeedForward,
    JointFeedForward,
    TransformerWrapper,
    fused_feedforward,
    is_mps_feedforward_available,
    mps_feedforward,
)
from x_transformers.feedforward import (
    FF_ACT_GELU,
    FF_ACT_GELU_TANH,
    FF_ACT_RELU,
    FF_ACT_RELU_SQUARED,
    FF_ACT_SIGMOID,
    FF_ACT_SILU,
    mps_feedforward_act,
)
from x_transformers.feedforward.ff_utils import ff_act_torch_fwd
from x_transformers.feedforward.mps_feedforward import _mps_dtype_supported

pytestmark = pytest.mark.skipif(
    not is_mps_feedforward_available(),
    reason = 'MPS with torch.mps.compile_shader not available'
)

DTYPE_TOLS = {
    torch.float32:  1e-4,
    torch.float16:  5e-3,
    torch.bfloat16: 5e-2,
}

def clone_leaf(*tensors):
    return tuple(
        t.detach().clone().requires_grad_(t.requires_grad) if t is not None else None
        for t in tensors
    )

def assert_close(actual, expected, atol, rtol = 1e-3):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    assert torch.allclose(actual.float(), expected.float(), atol = atol, rtol = rtol), (
        f'max_diff={(actual.float() - expected.float()).abs().max().item():.6g}, atol={atol}'
    )

def skip_if_unsupported_dtype(dtype):
    if not _mps_dtype_supported(dtype):
        pytest.skip(f'MPS Metal shader does not support {dtype} on this host')

# 1. Direct mps_feedforward_act kernel forward & backward across dtypes, GLU/non-GLU, activations, biases

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('glu', (True, False))
@param('act_id', (
    FF_ACT_SILU,
    FF_ACT_GELU,
    FF_ACT_GELU_TANH,
    FF_ACT_RELU_SQUARED,
    FF_ACT_RELU,
    FF_ACT_SIGMOID,
))
@param('has_bias', (False, True))
def test_mps_feedforward_act_variants(dtype, glu, act_id, has_bias):
    skip_if_unsupported_dtype(dtype)
    torch.manual_seed(0)

    b, n, d = 3, 29, 137
    d_in = 2 * d if glu else d
    x = torch.randn(b, n, d_in, device = 'mps', dtype = dtype, requires_grad = True)
    bias = torch.randn(d_in, device = 'mps', dtype = dtype, requires_grad = True) if has_bias else None
    mult_bias = torch.randn(d, device = 'mps', dtype = dtype, requires_grad = True) if glu else None
    dy = torch.randn(b, n, d, device = 'mps', dtype = dtype)

    x_ref, b_ref, m_ref = clone_leaf(x, bias, mult_bias)

    out = mps_feedforward_act(x, bias, glu = glu, mult_bias = mult_bias, act_id = act_id)
    out.backward(dy)

    ref = ff_act_torch_fwd(x_ref, b_ref, mult_bias = m_ref, glu = glu, act_id = act_id)
    ref.backward(dy)
    torch.mps.synchronize()

    tol = DTYPE_TOLS[dtype]
    assert_close(out, ref, tol)
    assert_close(x.grad, x_ref.grad, tol)
    if has_bias:
        assert_close(bias.grad, b_ref.grad, tol * 4)
    if glu:
        assert_close(mult_bias.grad, m_ref.grad, tol * 4)

# 2. Softclamp: SituGLU (up + gate) and non-GLU pre-activation softclamp

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('act_id', (FF_ACT_SILU, FF_ACT_GELU, FF_ACT_GELU_TANH))
def test_mps_feedforward_glu_softclamp(dtype, act_id):
    skip_if_unsupported_dtype(dtype)
    torch.manual_seed(1)

    x = (torch.randn(2, 33, 2 * 96, device = 'mps', dtype = dtype) * 4.0).detach().requires_grad_(True)
    bias = torch.randn(2 * 96, device = 'mps', dtype = dtype, requires_grad = True)
    mult_bias = torch.randn(96, device = 'mps', dtype = dtype, requires_grad = True)
    dy = torch.randn(2, 33, 96, device = 'mps', dtype = dtype)

    x_ref, b_ref, m_ref = clone_leaf(x, bias, mult_bias)

    out = mps_feedforward_act(
        x, bias, glu = True, mult_bias = mult_bias,
        act_id = act_id, up_softclamp = 10.0, gate_softclamp = 4.0,
    )
    out.backward(dy)

    ref = ff_act_torch_fwd(
        x_ref, b_ref, mult_bias = m_ref, glu = True,
        act_id = act_id, up_softclamp = 10.0, gate_softclamp = 4.0,
    )
    ref.backward(dy)
    torch.mps.synchronize()

    tol = DTYPE_TOLS[dtype]
    assert_close(out, ref, tol)
    assert_close(x.grad, x_ref.grad, tol)
    assert_close(bias.grad, b_ref.grad, tol * 4)
    assert_close(mult_bias.grad, m_ref.grad, tol * 4)

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('act_id', (FF_ACT_SILU, FF_ACT_GELU, FF_ACT_RELU_SQUARED))
def test_mps_feedforward_non_glu_softclamp(dtype, act_id):
    skip_if_unsupported_dtype(dtype)
    torch.manual_seed(1)

    x = (torch.randn(2, 33, 96, device = 'mps', dtype = dtype) * 4.0).detach().requires_grad_(True)
    bias = torch.randn(96, device = 'mps', dtype = dtype, requires_grad = True)
    dy = torch.randn(2, 33, 96, device = 'mps', dtype = dtype)

    x_ref, b_ref = clone_leaf(x, bias)

    out = mps_feedforward_act(x, bias, glu = False, act_id = act_id, softclamp_value = 6.0)
    out.backward(dy)

    ref = ff_act_torch_fwd(x_ref, b_ref, glu = False, act_id = act_id, softclamp_value = 6.0)
    ref.backward(dy)
    torch.mps.synchronize()

    tol = DTYPE_TOLS[dtype]
    assert_close(out, ref, tol)
    assert_close(x.grad, x_ref.grad, tol)
    assert_close(bias.grad, b_ref.grad, tol * 4)

# 3. Fused FiLM / cond_scale_offset (GLU & non-GLU, with & without scale, with & without prefix mem)

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('glu', (True, False))
@param('has_scale', (False, True))
@param('mem_len', (0, 7))
def test_mps_feedforward_cond_scale_offset(dtype, glu, has_scale, mem_len):
    skip_if_unsupported_dtype(dtype)
    torch.manual_seed(2)

    b, n_cond, d = 2, 19, 128
    d_in = 2 * d if glu else d
    seq_len = mem_len + n_cond
    x = torch.randn(b, seq_len, d_in, device = 'mps', dtype = dtype, requires_grad = True)
    bias = torch.randn(d_in, device = 'mps', dtype = torch.float32, requires_grad = True)
    scale = (torch.randn(b, n_cond, d_in, device = 'mps', dtype = torch.float32) * 0.25).detach().requires_grad_(True) if has_scale else None
    offset = (torch.randn(b, n_cond, d_in, device = 'mps', dtype = torch.float32) * 0.25).detach().requires_grad_(True)
    mult_bias = torch.randn(d, device = 'mps', dtype = torch.float32, requires_grad = True) if glu else None
    dy = torch.randn(b, seq_len, d, device = 'mps', dtype = dtype)

    x_ref, b_ref, s_ref, o_ref, m_ref = clone_leaf(x, bias, scale, offset, mult_bias)

    kw = dict(glu = glu, act_id = FF_ACT_SILU)
    if glu:
        kw.update(up_softclamp = 25.0, gate_softclamp = 4.0)
    else:
        kw.update(softclamp_value = 8.0)

    out = mps_feedforward_act(x, bias, scale = scale, offset = offset, mult_bias = mult_bias, **kw)
    out.backward(dy)

    ref = ff_act_torch_fwd(x_ref, b_ref, s_ref, o_ref, m_ref, **kw)
    ref.backward(dy)
    torch.mps.synchronize()

    tol = DTYPE_TOLS[dtype]
    assert_close(out, ref, tol)
    assert_close(x.grad, x_ref.grad, tol)
    assert_close(bias.grad, b_ref.grad, tol * 4)
    assert_close(offset.grad, o_ref.grad, tol * 4)
    if glu:
        assert_close(mult_bias.grad, m_ref.grad, tol * 4)
    if has_scale:
        assert_close(scale.grad, s_ref.grad, tol * 4)

# 4. Shapes, chunk boundaries, non-contiguous, empty tensors

@param('shape', (
    (2 * 64,),
    (1, 2 * 1),
    (5, 2 * 7),
    (64, 2 * 33),
    (65, 2 * 33),
    (2, 130, 2 * 513),
    (2, 3, 5, 2 * 64),
    (0, 8, 2 * 32),
    (2, 0, 2 * 32),
))
def test_mps_feedforward_shapes_and_empty(shape):
    torch.manual_seed(3)
    d = shape[-1] // 2
    x = torch.randn(*shape, device = 'mps', dtype = torch.float32, requires_grad = True)
    bias = torch.randn(2 * d, device = 'mps', dtype = torch.float32, requires_grad = True)
    mult_bias = torch.randn(d, device = 'mps', dtype = torch.float32, requires_grad = True)
    dy = torch.randn(*shape[:-1], d, device = 'mps', dtype = torch.float32)

    x_ref, b_ref, m_ref = clone_leaf(x, bias, mult_bias)

    out = mps_feedforward_act(x, bias, glu = True, mult_bias = mult_bias, act_id = FF_ACT_SILU)
    out.backward(dy)

    ref = ff_act_torch_fwd(x_ref, b_ref, mult_bias = m_ref, glu = True, act_id = FF_ACT_SILU)
    ref.backward(dy)
    torch.mps.synchronize()

    assert_close(out, ref, 1e-4)
    assert_close(x.grad, x_ref.grad, 1e-4)
    assert_close(bias.grad, b_ref.grad, 5e-4)
    assert_close(mult_bias.grad, m_ref.grad, 5e-4)

def test_mps_feedforward_non_contiguous():
    torch.manual_seed(4)
    base = torch.randn(7, 4, 2 * 48, device = 'mps', dtype = torch.float32)
    x = base.transpose(0, 1).detach().requires_grad_(True)
    assert not x.is_contiguous()
    dy = torch.randn(48, 4, 7, device = 'mps', dtype = torch.float32).permute(1, 2, 0)
    assert not dy.is_contiguous()

    x_ref = x.detach().clone().requires_grad_(True)
    out = mps_feedforward_act(x, glu = True, act_id = FF_ACT_SILU)
    out.backward(dy)

    ref = ff_act_torch_fwd(x_ref, glu = True, act_id = FF_ACT_SILU)
    ref.backward(dy)
    torch.mps.synchronize()

    assert_close(out, ref, 1e-4)
    assert_close(x.grad, x_ref.grad, 1e-4)

# 5. Extreme values stability (no NaN / Inf)

@param('glu', (True, False))
@param('act_id', (
    FF_ACT_SILU,
    FF_ACT_GELU,
    FF_ACT_GELU_TANH,
    FF_ACT_RELU_SQUARED,
    FF_ACT_RELU,
    FF_ACT_SIGMOID,
))
@param('softclamp', (False, True))
def test_mps_feedforward_extreme_values(glu, act_id, softclamp):
    if glu and softclamp and act_id not in (FF_ACT_SILU, FF_ACT_GELU, FF_ACT_GELU_TANH):
        pytest.skip('glu softclamp only applies to silu / gelu')

    vals = torch.tensor([-1000.0, -50.0, -10.0, -1e-4, 0.0, 1e-4, 10.0, 50.0, 1000.0], device = 'mps', dtype = torch.float32)
    if glu:
        up = torch.ones_like(vals) * 2.0
        x = torch.cat((up, vals), dim = -1).unsqueeze(0).requires_grad_(True)
    else:
        x = vals.unsqueeze(0).requires_grad_(True)
    dy = torch.ones(1, len(vals), device = 'mps', dtype = torch.float32)

    out = mps_feedforward_act(
        x,
        glu = glu,
        act_id = act_id,
        up_softclamp = (25.0 if (glu and softclamp) else 0.0),
        gate_softclamp = (4.0 if (glu and softclamp) else 0.0),
        softclamp_value = (10.0 if (not glu and softclamp) else 0.0),
    )
    out.backward(dy)
    torch.mps.synchronize()

    assert torch.isfinite(out).all()
    assert torch.isfinite(x.grad).all()

# 6. Partial requires_grad subsets (including need_dx=False, need_dbias=True)

@param('req_x', (False, True))
@param('req_b', (False, True))
@param('req_s', (False, True))
@param('req_o', (False, True))
@param('req_m', (False, True))
def test_mps_feedforward_partial_grads(req_x, req_b, req_s, req_o, req_m):
    if not any((req_x, req_b, req_s, req_o, req_m)):
        return

    torch.manual_seed(5)
    b, n, d = 2, 12, 32
    x = torch.randn(b, n, 2 * d, device = 'mps', requires_grad = req_x)
    bias = torch.randn(2 * d, device = 'mps', requires_grad = req_b)
    scale = torch.randn(b, n, 2 * d, device = 'mps', requires_grad = req_s)
    offset = torch.randn(b, n, 2 * d, device = 'mps', requires_grad = req_o)
    mult_bias = torch.randn(d, device = 'mps', requires_grad = req_m)
    dy = torch.randn(b, n, d, device = 'mps')

    x_ref, b_ref, s_ref, o_ref, m_ref = clone_leaf(x, bias, scale, offset, mult_bias)

    out = mps_feedforward_act(x, bias, glu = True, scale = scale, offset = offset, mult_bias = mult_bias)
    out.backward(dy)

    ref = ff_act_torch_fwd(x_ref, b_ref, s_ref, o_ref, m_ref, glu = True)
    ref.backward(dy)
    torch.mps.synchronize()

    assert_close(out, ref, 1e-4)
    for t, t_ref, req in ((x, x_ref, req_x), (bias, b_ref, req_b), (scale, s_ref, req_s), (offset, o_ref, req_o), (mult_bias, m_ref, req_m)):
        if req:
            assert_close(t.grad, t_ref.grad, 5e-4)
        else:
            assert t.grad is None

# 7. Fused dropout: exact gradient check, determinism, statistics

@param('glu', (True, False))
def test_mps_feedforward_fused_dropout(glu):
    torch.manual_seed(6)
    p = 0.3
    d = 32
    d_in = 2 * d if glu else d
    x = torch.randn(4, 16, d_in, device = 'mps', dtype = torch.float32, requires_grad = True)
    bias = torch.randn(d_in, device = 'mps', dtype = torch.float32, requires_grad = True)
    mult_bias = torch.randn(d, device = 'mps', dtype = torch.float32, requires_grad = True) if glu else None
    dy = torch.randn(4, 16, d, device = 'mps', dtype = torch.float32)

    y1 = mps_feedforward_act(x, bias, glu = glu, mult_bias = mult_bias, dropout_p = p, seed = 12345)
    y2 = mps_feedforward_act(x, bias, glu = glu, mult_bias = mult_bias, dropout_p = p, seed = 12345)
    y3 = mps_feedforward_act(x, bias, glu = glu, mult_bias = mult_bias, dropout_p = p, seed = 54321)
    torch.mps.synchronize()
    assert torch.equal(y1, y2)
    assert not torch.equal(y1, y3)

    keep_mask = (y1 != 0).detach()
    y1.backward(dy)

    x_ref, b_ref, m_ref = clone_leaf(x, bias, mult_bias)
    ref = ff_act_torch_fwd(x_ref, b_ref, mult_bias = m_ref, glu = glu, dropout_mask = keep_mask, dropout_p = p)
    ref.backward(dy)
    torch.mps.synchronize()

    assert_close(y1, ref, 1e-4)
    assert_close(x.grad, x_ref.grad, 1e-4)
    assert_close(bias.grad, b_ref.grad, 5e-4)
    if glu:
        assert_close(mult_bias.grad, m_ref.grad, 5e-4)

    big_x = torch.ones(256, 2 * 512 if glu else 512, device = 'mps', dtype = torch.float32)
    y_stat = mps_feedforward_act(big_x, glu = glu, dropout_p = p, seed = 777)
    y_nodrop = mps_feedforward_act(big_x, glu = glu, dropout_p = 0.0)
    torch.mps.synchronize()
    keep_rate = (y_stat != 0).float().mean().item()
    assert abs(keep_rate - (1.0 - p)) < 0.01
    assert abs(y_stat.mean().item() - y_nodrop.mean().item()) < 0.02

# 8. Double backward (create_graph=True)

@param('glu', (True, False))
@param('dropout_p', (0.0, 0.25))
def test_mps_feedforward_double_backward(glu, dropout_p):
    torch.manual_seed(7)
    b, n, d = 2, 10, 24
    d_in = 2 * d if glu else d
    x = torch.randn(b, n, d_in, device = 'mps', dtype = torch.float32, requires_grad = True)
    bias = torch.randn(d_in, device = 'mps', dtype = torch.float32, requires_grad = True)
    scale = (torch.randn(b, n, d_in, device = 'mps', dtype = torch.float32) * 0.2).detach().requires_grad_(True)
    offset = (torch.randn(b, n, d_in, device = 'mps', dtype = torch.float32) * 0.2).detach().requires_grad_(True)
    mult_bias = torch.randn(d, device = 'mps', dtype = torch.float32, requires_grad = True) if glu else None

    kw = dict(glu = glu, act_id = FF_ACT_SILU, dropout_p = dropout_p)
    if glu:
        kw.update(up_softclamp = 10.0, gate_softclamp = 4.0)
    else:
        kw.update(softclamp_value = 6.0)

    out = mps_feedforward_act(x, bias, scale = scale, offset = offset, mult_bias = mult_bias, seed = 999, **kw)
    keep_mask = (out != 0).detach() if dropout_p > 0.0 else None

    targets = (x, bias, scale, offset, mult_bias) if glu else (x, bias, scale, offset)
    g1 = torch.autograd.grad(out.sum(), targets, create_graph = True)
    loss2 = sum(g.square().sum() for g in g1)
    g2 = torch.autograd.grad(loss2, targets)

    x_ref, b_ref, s_ref, o_ref, m_ref = clone_leaf(x, bias, scale, offset, mult_bias)
    ref = ff_act_torch_fwd(x_ref, b_ref, s_ref, o_ref, m_ref, dropout_mask = keep_mask, **kw)
    targets_ref = (x_ref, b_ref, s_ref, o_ref, m_ref) if glu else (x_ref, b_ref, s_ref, o_ref)
    g1_ref = torch.autograd.grad(ref.sum(), targets_ref, create_graph = True)
    loss2_ref = sum(g.square().sum() for g in g1_ref)
    g2_ref = torch.autograd.grad(loss2_ref, targets_ref)
    torch.mps.synchronize()

    for a, b_t in zip(g2, g2_ref):
        assert_close(a, b_t, 2e-3)

# 9. Functional mps_feedforward / fused_feedforward entry points

@param('glu', (True, False))
@param('has_bias', (False, True))
def test_mps_feedforward_functional_api(glu, has_bias):
    torch.manual_seed(12)
    dim, inner_dim, dim_out = 32, 96, 40
    in_out = 2 * inner_dim if glu else inner_dim

    x = torch.randn(2, 16, dim, device = 'mps', requires_grad = True)
    w_in = torch.randn(in_out, dim, device = 'mps', requires_grad = True)
    w_out = torch.randn(dim_out, inner_dim, device = 'mps', requires_grad = True)
    b_in = torch.randn(in_out, device = 'mps', requires_grad = True) if has_bias else None
    b_out = torch.randn(dim_out, device = 'mps', requires_grad = True) if has_bias else None
    deep_embed = torch.randn(2, 16, dim_out, device = 'mps', requires_grad = True)
    dy = torch.randn(2, 16, dim_out, device = 'mps')

    x_r, wi_r, wo_r, bi_r, bo_r, de_r = clone_leaf(x, w_in, w_out, b_in, b_out, deep_embed)

    out = mps_feedforward(x, w_in, w_out, b_in, b_out, glu = glu, act_id = FF_ACT_SILU, deep_embed = deep_embed)
    out.backward(dy)

    proj_r = torch.nn.functional.linear(x_r, wi_r, bi_r)
    act_r = ff_act_torch_fwd(proj_r, glu = glu, act_id = FF_ACT_SILU)
    ref = torch.nn.functional.linear(act_r, wo_r, bo_r) * de_r
    ref.backward(dy)

    out_auto = fused_feedforward(x.detach(), w_in.detach(), w_out.detach(), b_in.detach() if has_bias else None, b_out.detach() if has_bias else None, glu = glu, act_id = FF_ACT_SILU, deep_embed = deep_embed.detach())
    torch.mps.synchronize()

    assert_close(out, ref, 5e-4)
    assert_close(out_auto, ref, 5e-4)
    assert_close(x.grad, x_r.grad, 1e-3)
    assert_close(w_in.grad, wi_r.grad, 2e-3)
    assert_close(w_out.grad, wo_r.grad, 2e-3)
    assert_close(deep_embed.grad, de_r.grad, 1e-3)
    if has_bias:
        assert_close(b_in.grad, bi_r.grad, 2e-3)
        assert_close(b_out.grad, bo_r.grad, 2e-3)

# 10. FeedForward module integration across full feature matrix (GLU and non-GLU)

@param('glu', (True, False))
@param('swish,relu_squared', ((True, False), (False, False), (False, True)))
@param('glu_mult_bias', (False, True))
@param('use_softclamp', (False, True))
@param('post_act_ln', (False, True))
@param('no_bias', (False, True))
@param('use_cond', (False, True))
@param('use_deep_embed', (False, True))
def test_mps_feedforward_module_features(glu, swish, relu_squared, glu_mult_bias, use_softclamp, post_act_ln, no_bias, use_cond, use_deep_embed):
    if not glu and glu_mult_bias:
        pytest.skip('glu_mult_bias only applies when glu=True')
    if glu and use_softclamp and relu_squared:
        pytest.skip('glu_softclamp only supports gelu and swish')

    torch.manual_seed(8)
    dim, dim_out, mult = 32, 40, 3
    inner_dim = int(dim * mult)
    cond_dim = 2 * inner_dim if glu else inner_dim

    ff_fused = FeedForward(
        dim = dim,
        dim_out = dim_out,
        mult = mult,
        glu = glu,
        swish = swish,
        relu_squared = relu_squared,
        glu_mult_bias = glu_mult_bias,
        glu_softclamp = glu and use_softclamp,
        softclamp_value = 6.0 if (not glu and use_softclamp) else None,
        post_act_ln = post_act_ln,
        no_bias = no_bias,
        fused = 'mps',
    ).to('mps')

    ff_ref = FeedForward(
        dim = dim,
        dim_out = dim_out,
        mult = mult,
        glu = glu,
        swish = swish,
        relu_squared = relu_squared,
        glu_mult_bias = glu_mult_bias,
        glu_softclamp = glu and use_softclamp,
        softclamp_value = 6.0 if (not glu and use_softclamp) else None,
        post_act_ln = post_act_ln,
        no_bias = no_bias,
        fused = False,
    ).to('mps')
    ff_ref.load_state_dict(ff_fused.state_dict())

    x = torch.randn(2, 16, dim, device = 'mps', requires_grad = True)
    x_ref = x.detach().clone().requires_grad_(True)
    deep_embed = torch.randn(2, 16, dim_out, device = 'mps', requires_grad = True) if use_deep_embed else None
    deep_embed_ref = deep_embed.detach().clone().requires_grad_(True) if use_deep_embed else None

    cond = None
    cond_ref = None
    if use_cond:
        sc = (torch.randn(2, 12, cond_dim, device = 'mps') * 0.2).detach().requires_grad_(True)
        off = (torch.randn(2, 12, cond_dim, device = 'mps') * 0.2).detach().requires_grad_(True)
        cond = (sc, off)
        cond_ref = (sc.detach().clone().requires_grad_(True), off.detach().clone().requires_grad_(True))

    dy = torch.randn(2, 16, dim_out, device = 'mps')

    out = ff_fused(x, deep_embed = deep_embed, cond_scale_offset = cond)
    out.backward(dy)

    ref = ff_ref(x_ref, deep_embed = deep_embed_ref, cond_scale_offset = cond_ref)
    ref.backward(dy)
    torch.mps.synchronize()

    assert_close(out, ref, 2e-4)
    assert_close(x.grad, x_ref.grad, 5e-4)
    for (n1, p1), (_, p2) in zip(ff_fused.named_parameters(), ff_ref.named_parameters()):
        assert_close(p1.grad, p2.grad, 1e-3), f'grad mismatch for {n1}'
    if use_deep_embed:
        assert_close(deep_embed.grad, deep_embed_ref.grad, 5e-4)
    if use_cond:
        assert_close(cond[0].grad, cond_ref[0].grad, 1e-3)
        assert_close(cond[1].grad, cond_ref[1].grad, 1e-3)

@param('amp_dtype', (torch.float16, torch.bfloat16))
@param('glu', (True, False))
def test_mps_feedforward_autocast(amp_dtype, glu):
    skip_if_unsupported_dtype(amp_dtype)
    torch.manual_seed(9)

    ff_fused = FeedForward(
        dim = 64, mult = 3, glu = glu, swish = True,
        glu_mult_bias = glu, glu_softclamp = glu,
        softclamp_value = None if glu else 8.0,
        fused = 'mps',
    ).to('mps')
    ff_ref = FeedForward(
        dim = 64, mult = 3, glu = glu, swish = True,
        glu_mult_bias = glu, glu_softclamp = glu,
        softclamp_value = None if glu else 8.0,
        fused = False,
    ).to('mps')
    ff_ref.load_state_dict(ff_fused.state_dict())

    x = torch.randn(2, 24, 64, device = 'mps', requires_grad = True)
    x_ref = x.detach().clone().requires_grad_(True)
    dy = torch.randn(2, 24, 64, device = 'mps')

    with torch.amp.autocast('mps', dtype = amp_dtype):
        out = ff_fused(x)
        ref = ff_ref(x_ref)

    out.float().backward(dy)
    ref.float().backward(dy)
    torch.mps.synchronize()

    tol = DTYPE_TOLS[amp_dtype]
    assert_close(out.float(), ref.float(), tol * 2, rtol = 2e-2)
    assert_close(x.grad, x_ref.grad, tol * 2, rtol = 2e-2)

@param('glu', (True, False))
def test_mps_feedforward_dropout_train_and_eval(glu):
    torch.manual_seed(10)
    ff_fused = FeedForward(64, glu = glu, swish = True, dropout = 0.25, sublayer_dropout = 0.1, fused = 'mps').to('mps')
    ff_ref = FeedForward(64, glu = glu, swish = True, dropout = 0.25, sublayer_dropout = 0.1, fused = False).to('mps')
    ff_ref.load_state_dict(ff_fused.state_dict())

    x = torch.randn(2, 16, 64, device = 'mps', requires_grad = True)
    out_train = ff_fused(x)
    out_train.sum().backward()
    torch.mps.synchronize()
    assert torch.isfinite(out_train).all()
    assert torch.isfinite(x.grad).all()

    ff_fused.eval()
    ff_ref.eval()
    with torch.no_grad():
        y_f = ff_fused(x)
        y_r = ff_ref(x)
    torch.mps.synchronize()
    assert_close(y_f, y_r, 2e-4)

def test_mps_feedforward_hooks_and_muon_params():
    ff = FeedForward(32, glu = True, swish = True, dropout = 0.2, fused = 'mps').to('mps')
    assert len(ff.muon_parameters()) == 2

    fired = []
    h1 = ff.ff[0].proj.register_forward_hook(lambda m, inp, out: fired.append('proj'))
    h2 = ff.ff[0].register_forward_hook(lambda m, inp, out: fired.append('glu'))
    h3 = ff.ff[1].register_forward_hook(lambda m, inp, out: fired.append('dropout'))
    h4 = ff.ff[2].register_forward_hook(lambda m, inp, out: fired.append('proj_out'))

    try:
        x = torch.randn(2, 8, 32, device = 'mps', requires_grad = True)
        ff(x).sum().backward()
        torch.mps.synchronize()
    finally:
        for h in (h1, h2, h3, h4):
            h.remove()

    assert fired == ['proj', 'glu', 'dropout', 'proj_out']

    ff_plain = FeedForward(32, glu = False, swish = True, dropout = 0.2, fused = 'mps').to('mps')
    assert 'ff.0.0.weight' in ff_plain.state_dict()
    assert len(ff_plain.muon_parameters()) == 2

    fired_plain = []
    hp = (
        ff_plain.ff[0][0].register_forward_hook(lambda m, inp, out: fired_plain.append('linear')),
        ff_plain.ff[0][1].register_forward_hook(lambda m, inp, out: fired_plain.append('act')),
        ff_plain.ff[0].register_forward_hook(lambda m, inp, out: fired_plain.append('proj_in')),
        ff_plain.ff[1].register_forward_hook(lambda m, inp, out: fired_plain.append('dropout')),
        ff_plain.ff[2].register_forward_hook(lambda m, inp, out: fired_plain.append('proj_out')),
    )
    try:
        x = torch.randn(2, 8, 32, device = 'mps', requires_grad = True)
        ff_plain(x).sum().backward()
        torch.mps.synchronize()
    finally:
        for h in hp:
            h.remove()

    assert fired_plain == ['linear', 'act', 'proj_in', 'dropout', 'proj_out']

def test_mps_feedforward_fallbacks_and_assertions():
    # auto mode falls back cleanly for unsupported activations
    for kw in (
        dict(glu = True, solu = True),
        dict(glu = False, solu = True),
        dict(glu = True, custom_activation = nn.ELU()),
        dict(glu = False, custom_activation = nn.ELU()),
    ):
        ff = FeedForward(32, fused = True, **kw).to('mps')
        x = torch.randn(2, 8, 32, device = 'mps', requires_grad = True)
        y = ff(x)
        y.sum().backward()
        torch.mps.synchronize()
        assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()

    # explicit backend='mps' rejects unsupported activations
    with pytest.raises(AssertionError):
        FeedForward(32, glu = True, solu = True, fused = 'mps')

    with pytest.raises(AssertionError):
        FeedForward(32, glu = False, custom_activation = nn.ELU(), fused = 'mps')

    # broadcast cond_scale_offset falls back cleanly on conditioning while still fusing activation
    ff = FeedForward(32, mult = 2, glu = True, swish = True, fused = 'mps').to('mps')
    ff_ref = FeedForward(32, mult = 2, glu = True, swish = True, fused = False).to('mps')
    ff_ref.load_state_dict(ff.state_dict())
    x = torch.randn(2, 8, 32, device = 'mps', requires_grad = True)
    x_ref = x.detach().clone().requires_grad_(True)
    sc = torch.randn(1, 8, 1, device = 'mps') * 0.2
    off = torch.randn(1, 8, 2 * 64, device = 'mps') * 0.2
    out = ff(x, cond_scale_offset = (sc, off))
    ref = ff_ref(x_ref, cond_scale_offset = (sc, off))
    out.sum().backward()
    ref.sum().backward()
    torch.mps.synchronize()
    assert_close(out, ref, 2e-4)
    assert_close(x.grad, x_ref.grad, 5e-4)

def test_mps_feedforward_e2e_transformer_and_joint_ff():
    torch.manual_seed(11)
    model = TransformerWrapper(
        num_tokens = 128,
        max_seq_len = 32,
        ff_deep_embed = True,
        attn_layers = Decoder(
            dim = 64,
            depth = 2,
            heads = 4,
            attn_flash = True,
            ff_glu = True,
            ff_swish = True,
            ff_glu_mult_bias = True,
            ff_glu_softclamp = True,
            ff_dropout = 0.1,
            ff_seq_cond = DSConvConditioner(64),
            ff_fused = 'mps',
        ),
    ).to('mps')

    tokens = torch.randint(0, 128, (2, 24), device = 'mps')
    logits = model(tokens)
    logits.sum().backward()
    torch.mps.synchronize()
    assert torch.isfinite(logits).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)

    jff = JointFeedForward(
        FeedForward(32, glu = True, swish = True, fused = 'mps'),
        FeedForward(32, glu = False, swish = False, softclamp_value = 8.0, fused = 'mps'),
    ).to('mps')
    x_joint = torch.randn(2, 12, 32, device = 'mps', requires_grad = True)
    y_joint = jff(x_joint, modality_lens = (5, 7), modality_types = (0, 1))
    y_joint.sum().backward()
    torch.mps.synchronize()
    assert torch.isfinite(y_joint).all() and torch.isfinite(x_joint.grad).all()
