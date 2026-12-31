import pytest
import torch
import torch.nn.functional as F

from x_transformers import (
    Attention,
    Decoder,
    Encoder,
    GradMask,
    JointAttention,
    TransformerWrapper,
)
from x_transformers.attend import (
    Attend,
    HyperbolicAttend,
    LearnedDistanceAttend,
    LucidAttend,
    is_mps_flash_available,
    is_triton_flash_available,
)
from x_transformers.attend.flash_utils import (
    DualRotaryPosEmb,
    SCORE_MODE_EUCLIDEAN,
    assert_valid_pos_cutoff,
    eval_jvp_via_vjp,
)
from x_transformers.attend.grad_mask import (
    GM_BOOL_PROG,
    GM_DENSE,
    GM_FLOAT_PROG,
    GM_NONE,
    pack_grad_masks,
)
from x_transformers.attend.mps_flash import mps_flash_attention
from x_transformers.attend.triton_flash import triton_flash_attention


def available_flash_backends():
    backends = []
    if is_mps_flash_available():
        backends.append(('mps', mps_flash_attention))
    if is_triton_flash_available():
        backends.append(('cuda', triton_flash_attention))
    return backends


FLASH_BACKENDS = available_flash_backends()


def _disable_tf32():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def _compare_flash_vs_eager(fn_flash, fn_eager, inputs, *, fwd_tol = 2e-4, grad_tol = 5e-4, params_flash = (), params_eager = ()):
    ins_f = [t.detach().clone().requires_grad_(t.requires_grad) for t in inputs]
    ins_e = [t.detach().clone().requires_grad_(t.requires_grad) for t in inputs]

    for p in (*params_flash, *params_eager):
        p.grad = None

    out_f = fn_flash(*ins_f)
    out_e = fn_eager(*ins_e)
    torch.testing.assert_close(out_f, out_e, atol = fwd_tol, rtol = fwd_tol)

    g = torch.randn_like(out_f)
    (out_f * g).sum().backward()
    (out_e * g).sum().backward()

    for idx, (a, b) in enumerate(zip(ins_f, ins_e)):
        if a.requires_grad:
            assert a.grad is not None and b.grad is not None, f'missing grad on input {idx}'
            torch.testing.assert_close(a.grad, b.grad, atol = grad_tol, rtol = grad_tol)

    for idx, (pf, pe) in enumerate(zip(params_flash, params_eager)):
        if pf.requires_grad and (pf.grad is not None or pe.grad is not None):
            assert pf.grad is not None and pe.grad is not None, f'missing grad on param {idx}'
            torch.testing.assert_close(pf.grad, pe.grad, atol = grad_tol, rtol = grad_tol)


# =============================================================================
# 1. GradMask AST, Algebra & 2-Buffer Bytecode Compiler Tests
# =============================================================================

def test_grad_mask_leaves_and_operators_exact():
    B, H, Q, K = 2, 3, 12, 15
    q_idx = torch.arange(Q).view(1, 1, Q, 1)
    k_idx = torch.arange(K).view(1, 1, 1, K)
    h_idx = torch.arange(H).view(1, H, 1, 1)
    b_idx = torch.arange(B).view(B, 1, 1, 1)
    causal_off = K - Q

    def mat(gm):
        return gm.materialize(Q, K, B, H, device = torch.device('cpu'), dtype = torch.float32)

    assert torch.equal(mat(GradMask.allow()), torch.ones(B, H, Q, K))
    assert torch.equal(mat(GradMask.block_all()), torch.zeros(B, H, Q, K))
    assert torch.equal(mat(GradMask.const(-0.75)), torch.full((B, H, Q, K), -0.75))

    # ranges, negative indices, slices, index lists
    assert torch.equal(mat(GradMask.rows(2, 7)), ((q_idx >= 2) & (q_idx < 7)).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.cols(-4, None)), (k_idx >= K - 4).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.rows(slice(1, 5))), ((q_idx >= 1) & (q_idx < 5)).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.rows(-1)), (q_idx == Q - 1).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.cols([0, 3, -1])), ((k_idx == 0) | (k_idx == 3) | (k_idx == K - 1)).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.heads(1, 3)), ((h_idx >= 1) & (h_idx < 3)).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.batches(0)), (b_idx == 0).float().expand(B, H, Q, K))

    # block, bands, causal, window, past, future, diag
    blk = GradMask.block(2, 6, 4, 10)
    assert torch.equal(mat(blk), ((q_idx >= 2) & (q_idx < 6) & (k_idx >= 4) & (k_idx < 10)).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.causal()), (k_idx <= q_idx + causal_off).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.strict_causal()), (k_idx < q_idx + causal_off).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.diag(1, causal_aligned = False)), (q_idx - k_idx == 1).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.window(4)), ((q_idx + causal_off - k_idx >= 0) & (q_idx + causal_off - k_idx <= 3)).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.past(3)), (q_idx + causal_off - k_idx >= 3).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.future()), (q_idx + causal_off - k_idx < 0).float().expand(B, H, Q, K))

    # boolean combinators (~, &, |, ^, without)
    a, b = GradMask.rows(0, 6), GradMask.cols(3, 11)
    ma, mb = mat(a).bool(), mat(b).bool()
    assert torch.equal(mat(~a), (~ma).float())
    assert torch.equal(mat(a & b), (ma & mb).float())
    assert torch.equal(mat(a | b), (ma | mb).float())
    assert torch.equal(mat(a ^ b), (ma ^ mb).float())
    assert torch.equal(mat(a.without(b)), (ma & ~mb).float())

    # presets: stop (1-arg & 2-arg), allow_only (1-arg & 2-arg), insulate, damp, reversal
    assert torch.equal(mat(GradMask.stop(a & b)), (~(ma & mb)).float())
    assert torch.equal(mat(GradMask.stop(slice(0, 6), slice(3, 11))), (~(ma & mb)).float())
    assert torch.equal(mat(GradMask.allow_only(a & b)), (ma & mb).float())
    assert torch.equal(mat(GradMask.allow_only(slice(0, 6), slice(3, 11))), (ma & mb).float())

    ins = GradMask.insulate(3, 8, q_offset = 1)
    # cols in [3, 8) are blocked for queries outside [2, 7)
    exp_ins = (((q_idx >= 2) & (q_idx < 7)) | ~((k_idx >= 3) & (k_idx < 8))).float().expand(B, H, Q, K)
    assert torch.equal(mat(ins), exp_ins)

    # open-ended insulate(start) protects [start, end)
    ins_open = GradMask.insulate(5)
    exp_ins_open = ((q_idx >= 5) | ~(k_idx >= 5)).float().expand(B, H, Q, K)
    assert torch.equal(mat(ins_open), exp_ins_open)

    # 1D, 2D (B, L), and 3D (B, H, L) row/col tensor broadcasting
    r2 = torch.randn(B, Q)
    c3 = torch.randn(B, H, K)
    torch.testing.assert_close(mat(GradMask.rows(r2) * GradMask.cols(c3)), r2.view(B, 1, Q, 1) * c3.view(B, H, 1, K))

    assert torch.equal(mat(GradMask.damp(blk, 0.25)), torch.where(mat(blk).bool(), 0.25, 1.0))
    assert torch.equal(mat(GradMask.reversal(blk, scale = 0.6)), torch.where(mat(blk).bool(), -0.6, 1.0))

    # segments & segment rules (including negative / OOB segment ids)
    q_seg = torch.tensor([[0, 0, 1, 1, 2, -1, 0, 1, 2, 2, 5, 0], [1, 1, 0, 0, 2, 2, -1, 0, 1, 1, 2, 0]])
    k_seg = torch.tensor([[0, 1, 1, 2, 2, -1, 0, 0, 1, 2, 0, 1, 2, 4, -1], [0, 0, 1, 1, 2, 0, 1, 2, -1, 0, 1, 2, 2, 0, 1]])
    rule = torch.tensor([[1.0, -0.5, 0.25], [0.0, 1.0, 0.75], [-1.0, 0.5, 0.0]])
    qs, ks = q_seg.view(B, 1, Q, 1), k_seg.view(B, 1, 1, K)
    assert torch.equal(mat(GradMask.same_segment(q_seg, k_seg)), ((qs >= 0) & (qs == ks)).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.cross_segment(q_seg, k_seg)), (qs != ks).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.segment_le(q_seg, k_seg)), ((qs >= 0) & (ks >= 0) & (ks <= qs)).float().expand(B, H, Q, K))
    assert torch.equal(mat(GradMask.segment_lt(q_seg, k_seg)), ((qs >= 0) & (ks >= 0) & (ks < qs)).float().expand(B, H, Q, K))

    valid_rule = (qs >= 0) & (qs < 3) & (ks >= 0) & (ks < 3)
    exp_rule = torch.where(valid_rule, rule[qs.clamp(0, 2), ks.clamp(0, 2)], 0.0).expand(B, H, Q, K)
    assert torch.equal(mat(GradMask.segment_rule(q_seg, k_seg, rule)), exp_rule)

    # continuous arithmetic, unary -, scale, clamp, nested pad_cols
    rw = torch.linspace(-1.0, 1.0, Q)
    cw = torch.linspace(0.5, 2.0, K)
    expr = (-GradMask.rows(rw) * GradMask.cols(cw) + 0.5).clamp(-0.8, 0.9)
    exp_expr = ((-rw.view(1, 1, Q, 1) * cw.view(1, 1, 1, K) + 0.5).clamp(-0.8, 0.9)).expand(B, H, Q, K)
    torch.testing.assert_close(mat(expr), exp_expr)

    # nested pad_cols on broadcast-col rows() mask
    padded = GradMask.rows(2, 6).pad_cols(left = 2, value = 0.0).pad_cols(left = 1, value = 1.0)
    m_pad = padded.materialize(Q, K + 3, B, H, device = torch.device('cpu'), dtype = torch.float32)
    assert torch.equal(m_pad[:, :, :, 0], torch.ones(B, H, Q))
    assert torch.equal(m_pad[:, :, :, 1:3], torch.zeros(B, H, Q, 2))
    assert torch.equal(m_pad[:, :, :, 3:], mat(GradMask.rows(2, 6)))


def test_grad_mask_compiler_modes_cascade_and_on_memory():
    device = torch.device('cpu')

    # mode selection: NONE, BOOL_PROG, FLOAT_PROG, DENSE
    packed_none = pack_grad_masks(None, GradMask.allow(), GradMask.const(1.0), ~GradMask.block_all(), 2, 4, 32, 32, device)
    assert packed_none.modes == (GM_NONE, GM_NONE, GM_NONE, GM_NONE)

    packed_bool = pack_grad_masks(
        GradMask.insulate(0, 16),
        GradMask.damp(GradMask.window(8), 0.2),
        GradMask.reversal(GradMask.block(0, 4, 4, 32), scale = 0.5),
        GradMask.where(GradMask.causal(), 1.5, -0.5),
        2, 4, 32, 32, device,
    )
    assert packed_bool.modes == (GM_BOOL_PROG, GM_BOOL_PROG, GM_BOOL_PROG, GM_BOOL_PROG)

    # 6-deep nested where cascade must compile to GM_FLOAT_PROG (depth-2 branch-flip), NOT spill to GM_DENSE!
    cascade = GradMask.const(1.0)
    for i in range(6):
        cascade = GradMask.where(GradMask.rows(i * 4, (i + 1) * 4), float(i) * 0.25 - 0.5, cascade)
    packed_cascade = pack_grad_masks(cascade, None, None, None, 2, 4, 32, 32, device)
    assert packed_cascade.modes[0] == GM_FLOAT_PROG

    dense_t = torch.randn(2, 1, 32, 32)
    packed_dense = pack_grad_masks(GradMask.dense(dense_t), None, None, None, 2, 4, 32, 32, device)
    assert packed_dense.modes[0] == GM_DENSE

    # O(N) memory guarantee at N = 4096 (N^2 float32 would be 67 MB)
    N = 4096
    row_w = torch.randn(2, N)
    col_w = torch.randn(2, N)
    seg = torch.randint(0, 4, (2, N))
    rule = torch.randn(4, 4)
    packed_big = pack_grad_masks(
        GradMask.insulate(0, 1024),
        GradMask.rows(row_w) * GradMask.cols(col_w) + 0.1,
        GradMask.where(GradMask.block(0, 16, 16, N), -0.5, GradMask.segment_rule(seg, seg, rule)),
        GradMask.reversal(GradMask.window(128), scale = 0.3),
        2, 8, N, N, device,
    )
    assert packed_big.modes == (GM_BOOL_PROG, GM_FLOAT_PROG, GM_FLOAT_PROG, GM_BOOL_PROG)
    total_bytes = packed_big.ibuf.numel() * packed_big.ibuf.element_size() + packed_big.fbuf.numel() * packed_big.fbuf.element_size()
    assert total_bytes < 256 * 1024, f'expected O(N) packed buffer (<256 KB), got {total_bytes} bytes'


# =============================================================================
# 2. Algebraic Gradient Laws & Kernel Parity Tests (MPS + CUDA Triton)
# =============================================================================

@pytest.mark.parametrize('device_str,flash_fn', FLASH_BACKENDS, ids = [b[0] for b in FLASH_BACKENDS])
def test_grad_mask_algebraic_laws(device_str, flash_fn):
    _disable_tf32()
    torch.manual_seed(7)
    device = torch.device(device_str)
    B, H, N, D = 2, 4, 24, 32

    q = torch.randn(B, H, N, D, device = device, requires_grad = True)
    k = torch.randn(B, H, N, D, device = device, requires_grad = True)
    v = torch.randn(B, H, N, D, device = device, requires_grad = True)
    g = torch.randn(B, H, N, D, device = device)

    # unmasked baseline
    o_base = flash_fn(q, k, v)
    gq0, gk0, gv0 = torch.autograd.grad((o_base * g).sum(), (q, k, v))

    # block_all -> identical forward, exact zero gradients
    o_zero = flash_fn(q, k, v, grad_mask = GradMask.block_all())
    torch.testing.assert_close(o_zero, o_base, atol = 1e-6, rtol = 1e-6)
    gq_z, gk_z, gv_z = torch.autograd.grad((o_zero * g).sum(), (q, k, v))
    assert gq_z.abs().max().item() == 0.0
    assert gk_z.abs().max().item() == 0.0
    assert gv_z.abs().max().item() == 0.0

    # const(-0.5) -> exact -0.5 scaling
    o_neg = flash_fn(q, k, v, grad_mask = GradMask.const(-0.5))
    gq_n, gk_n, gv_n = torch.autograd.grad((o_neg * g).sum(), (q, k, v))
    torch.testing.assert_close(gq_n, -0.5 * gq0, atol = 1e-4, rtol = 1e-4)
    torch.testing.assert_close(gk_n, -0.5 * gk0, atol = 1e-4, rtol = 1e-4)
    torch.testing.assert_close(gv_n, -0.5 * gv0, atol = 1e-4, rtol = 1e-4)

    # Pi-Zero insulation: loss ONLY on queries [8, N) -> exact zero grad on K[:, :, :8], V[:, :, :8]
    g_tail = torch.zeros_like(g)
    g_tail[:, :, 8:] = torch.randn_like(g[:, :, 8:])
    o_ins = flash_fn(q, k, v, grad_mask = GradMask.insulate(0, 8))
    gq_i, gk_i, gv_i = torch.autograd.grad((o_ins * g_tail).sum(), (q, k, v))
    assert gk_i[:, :, :8].abs().max().item() == 0.0
    assert gv_i[:, :, :8].abs().max().item() == 0.0
    assert gq_i[:, :, 8:].abs().max().item() > 1e-3

    # Adversarial reversal law: loss ONLY on probe rows [0, 2), reversal(-lam) on K/V from [0, 2) -> [2, N), +1 on Q
    lam = 0.7
    g_probe = torch.zeros_like(g)
    g_probe[:, :, :2] = torch.randn_like(g[:, :, :2])
    gm_rev = GradMask.reversal(GradMask.block(0, 2, 2, N), scale = lam)
    o_u = flash_fn(q, k, v)
    gq_u, gk_u, gv_u = torch.autograd.grad((o_u * g_probe).sum(), (q, k, v))
    o_r = flash_fn(q, k, v, grad_mask_k = gm_rev, grad_mask_v = gm_rev)
    gq_r, gk_r, gv_r = torch.autograd.grad((o_r * g_probe).sum(), (q, k, v))
    torch.testing.assert_close(gq_r, gq_u, atol = 1e-4, rtol = 1e-4)
    torch.testing.assert_close(gk_r[:, :, 2:], -lam * gk_u[:, :, 2:], atol = 1e-4, rtol = 1e-4)
    torch.testing.assert_close(gv_r[:, :, 2:], -lam * gv_u[:, :, 2:], atol = 1e-4, rtol = 1e-4)
    torch.testing.assert_close(gk_r[:, :, :2], gk_u[:, :, :2], atol = 1e-4, rtol = 1e-4)
    torch.testing.assert_close(gv_r[:, :, :2], gv_u[:, :, :2], atol = 1e-4, rtol = 1e-4)


@pytest.mark.parametrize('device_str,flash_fn', FLASH_BACKENDS, ids = [b[0] for b in FLASH_BACKENDS])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_grad_mask_mixed_4_modes_and_dtypes(device_str, flash_fn, dtype):
    _disable_tf32()
    torch.manual_seed(11)
    device = torch.device(device_str)
    B, H, Q, K, D_qk, D_v = 2, 4, 29, 37, 32, 48

    q = torch.randn(B, H, Q, D_qk, device = device, dtype = dtype, requires_grad = True)
    k = torch.randn(B, 2, K, D_qk, device = device, dtype = dtype, requires_grad = True)
    v = torch.randn(B, 2, K, D_v, device = device, dtype = dtype, requires_grad = True)

    seg_q = torch.randint(0, 3, (B, Q), device = device)
    seg_k = torch.randint(0, 3, (B, K), device = device)
    rule = torch.tensor([[1.0, 0.25, -0.5], [0.0, 1.0, 0.75], [-0.25, 0.5, 1.0]], device = device)

    gm_q = GradMask.insulate(5, 20)
    gm_k = GradMask.where(GradMask.block(0, 12, 0, 18), -0.7, GradMask.segment_rule(seg_q, seg_k, rule))
    gm_v = GradMask.dense(torch.randn(B, 1, Q, K, device = device))
    gm_b = GradMask.reversal(GradMask.band(-4, 4), scale = 0.6)

    fwd_tol = 2e-4 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 2e-2)
    grad_tol = 5e-4 if dtype == torch.float32 else (1.5e-2 if dtype == torch.float16 else 6e-2)

    attn_f = Attend(flash = True, causal = True, softclamp_logits = True, logit_softclamp_value = 30.0).to(device)
    attn_e = Attend(flash = False, causal = True, softclamp_logits = True, logit_softclamp_value = 30.0).to(device)

    _compare_flash_vs_eager(
        lambda q_, k_, v_: attn_f(q_, k_, v_, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_b)[0],
        lambda q_, k_, v_: attn_e(q_, k_, v_, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_b)[0],
        [q, k, v],
        fwd_tol = fwd_tol,
        grad_tol = grad_tol,
    )


@pytest.mark.parametrize('device_str,flash_fn', FLASH_BACKENDS, ids = [b[0] for b in FLASH_BACKENDS])
@pytest.mark.parametrize('variant', [
    'mask_2d',
    'mask_4d',
    'sink',
    'cog_all',
    'cog_partial',
    'talking_heads',
    'l2',
    'l2_antipodal',
    'minkowski_scalar',
    'minkowski_per_head',
    'minkowski_geodesic',
    'minkowski_antipodal',
    'rotary',
    'pope_same_gm',
    'pope_asym_gm',
    'rel_proj',
    'pos_cutoff',
    'add_zero_kv',
])
def test_grad_mask_feature_matrix_parity(device_str, flash_fn, variant):
    _disable_tf32()
    torch.manual_seed(42)
    device = torch.device(device_str)
    B, H, Q, K, D = 2, 4, 21, 21, 32

    q = torch.randn(B, H, Q, D, device = device, requires_grad = True)
    k = torch.randn(B, H, K, D, device = device, requires_grad = True)
    v = torch.randn(B, H, K, D, device = device, requires_grad = True)

    row_w = torch.randn(B, Q, device = device)
    col_w = torch.randn(B, K, device = device)
    gm_q = GradMask.rows(row_w) * GradMask.cols(col_w) + 0.2
    gm_k = GradMask.reversal(GradMask.block(0, 8, 8, K), scale = 0.5)
    gm_v = GradMask.damp(GradMask.rows(6, 16), 0.3)
    gm_b = gm_q if variant == 'pope_same_gm' else GradMask.stop(GradMask.window(5))

    init_kw = {}
    fwd_kw = dict(grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_b)
    extra_inputs = []
    grad_tol = 5e-4

    if variant == 'mask_2d':
        mask = torch.ones(B, K, dtype = torch.bool, device = device)
        mask[:, -3:] = False
        fwd_kw['mask'] = mask
    elif variant == 'mask_4d':
        mask = torch.rand(B, 1, Q, K, device = device) > 0.3
        mask[..., 0] = True
        fwd_kw['mask'] = mask
    elif variant == 'sink':
        sink = torch.randn(B, H, Q, device = device, requires_grad = True)
        extra_inputs.append(('sink_logits', sink))
    elif variant == 'cog_all':
        init_kw['cog_signed'] = True
    elif variant == 'cog_partial':
        init_kw['cog_signed'] = [True, False, True, False]
        init_kw['heads'] = H
    elif variant == 'talking_heads':
        init_kw.update(pre_talking_heads = True, post_talking_heads = True, pre_scale_post_talking_heads = True, heads = H)
        grad_tol = 3e-3
    elif variant == 'l2':
        init_kw['l2_distance'] = True
    elif variant == 'l2_antipodal':
        init_kw['l2_distance_antipodal'] = True
    elif variant == 'minkowski_scalar':
        extra_inputs.append(('minkowski_curvature', torch.tensor(0.35, device = device, requires_grad = True)))
    elif variant == 'minkowski_per_head':
        extra_inputs.append(('minkowski_curvature', torch.linspace(0.2, 0.8, H, device = device).requires_grad_(True)))
    elif variant == 'minkowski_geodesic':
        extra_inputs.append(('minkowski_curvature', torch.tensor(0.4, device = device, requires_grad = True)))
        fwd_kw['minkowski_geodesic'] = True
    elif variant == 'minkowski_antipodal':
        extra_inputs.append(('minkowski_curvature', torch.tensor(0.4, device = device, requires_grad = True)))
        fwd_kw['minkowski_antipodal'] = True
    elif variant == 'rotary':
        from x_transformers.x_transformers import RotaryEmbedding, apply_rotary_pos_emb
        freqs, _ = RotaryEmbedding(D).to(device)(torch.arange(Q, device = device))
        _compare_flash_vs_eager(
            lambda q_, k_, v_: flash_fn(q_, k_, v_, rotary_pos_emb = (freqs, 1.0), grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v),
            lambda q_, k_, v_: Attend(flash = False)(apply_rotary_pos_emb(q_, freqs), apply_rotary_pos_emb(k_, freqs), v_, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v)[0],
            [q, k, v],
        )
        return
    elif variant in ('pope_same_gm', 'pope_asym_gm'):
        freqs = torch.randn(Q, D, device = device)
        pb = torch.randn(H, 1, D, device = device, requires_grad = True)
        from x_transformers.x_transformers import apply_polar_to_qk
        from x_transformers.attend.grad_mask import modulate_sim_grad, modulate_v_out
        def pope_ref(q_, k_, v_, pb_):
            def raw_sim(qi, ki, params):
                qp, kp = apply_polar_to_qk(qi, ki, (freqs, params[0]))
                return torch.einsum('bhid,bhjd->bhij', qp, kp) * (D ** -0.5)
            mq = gm_q.materialize(Q, K, B, H, device = device, dtype = torch.float32)
            mk = gm_k.materialize(Q, K, B, H, device = device, dtype = torch.float32)
            mv = gm_v.materialize(Q, K, B, H, device = device, dtype = torch.float32)
            mb = gm_b.materialize(Q, K, B, H, device = device, dtype = torch.float32)
            sim = modulate_sim_grad(raw_sim, q_, k_, params = (pb_,), m_q = mq, m_k = mk, m_bias = mb)
            attn = F.softmax(sim, dim = -1)
            return modulate_v_out(attn, v_, mv, 'bhij,bhjd->bhid')
        _compare_flash_vs_eager(
            lambda q_, k_, v_, pb_: flash_fn(q_, k_, v_, polar_pos_emb = (freqs, pb_), grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_b),
            pope_ref,
            [q, k, v, pb],
        )
        return
    elif variant == 'rel_proj':
        rw = torch.randn(B, H, Q, 4, device = device, requires_grad = True)
        rb = torch.randn(4, 12, device = device, requires_grad = True)
        def rel_proj_ref(q_, k_, v_, rw_, rb_):
            q_idx = torch.arange(Q, device = device)
            k_idx = torch.arange(K, device = device)
            dist = q_idx[:, None] - k_idx[None, :]
            valid = (dist >= 0) & (dist < rb_.shape[-1])
            curves = torch.einsum('bhir,rd->bhid', rw_, rb_)
            idx = dist.clamp(0, rb_.shape[-1] - 1).view(1, 1, Q, K).expand(B, H, Q, K)
            bias = curves.gather(-1, idx).masked_fill(~valid.view(1, 1, Q, K), 0.0)
            return Attend(flash = False, causal = True)(q_, k_, v_, attn_bias = bias, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_b)[0]
        _compare_flash_vs_eager(
            lambda q_, k_, v_, rw_, rb_: flash_fn(q_, k_, v_, causal = True, rel_proj_pos_bias = (rw_, rb_), grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_b),
            rel_proj_ref,
            [q, k, v, rw, rb],
        )
        return
    elif variant == 'pos_cutoff':
        # rel_pos_emb_max_past only runs on fused flash (eager rejects it); verify flash vs finite-masked algebraic check
        freqs = torch.randn(Q, D, device = device)
        o_u = flash_fn(q, k, v, causal = True, rotary_pos_emb = (freqs, 1.0), rel_pos_emb_max_past = 6)
        o_m = flash_fn(q, k, v, causal = True, rotary_pos_emb = (freqs, 1.0), rel_pos_emb_max_past = 6, grad_mask = GradMask.const(-0.5))
        g = torch.randn_like(o_u)
        gu = torch.autograd.grad((o_u * g).sum(), (q, k, v))
        gm_g = torch.autograd.grad((o_m * g).sum(), (q, k, v))
        for a, b in zip(gm_g, gu):
            torch.testing.assert_close(a, -0.5 * b, atol = 2e-4, rtol = 2e-4)
        return
    elif variant == 'add_zero_kv':
        init_kw['add_zero_kv'] = True

    attn_f = Attend(flash = True, **init_kw).to(device)
    with torch.no_grad():
        for p in attn_f.parameters():
            p.add_(0.15 * torch.randn_like(p))
    attn_e = Attend(flash = False, **init_kw).to(device)
    attn_e.load_state_dict(attn_f.state_dict())

    def call_mod(mod, q_, k_, v_, *extras):
        kw = {**fwd_kw, **dict(zip((n for n, _ in extra_inputs), extras))}
        return mod(q_, k_, v_, **kw)[0]

    _compare_flash_vs_eager(
        lambda *args: call_mod(attn_f, *args),
        lambda *args: call_mod(attn_e, *args),
        [q, k, v, *[t for _, t in extra_inputs]],
        grad_tol = grad_tol,
        params_flash = list(attn_f.parameters()),
        params_eager = list(attn_e.parameters()),
    )


@pytest.mark.skipif(not is_triton_flash_available(), reason = 'Triton CUDA flash not available')
def test_triton_grad_mask_bias_and_dropout():
    _disable_tf32()
    torch.manual_seed(99)
    device = torch.device('cuda')
    B, H, Q, K, D = 2, 4, 25, 31, 32

    q = torch.randn(B, H, Q, D, device = device, requires_grad = True)
    k = torch.randn(B, H, K, D, device = device, requires_grad = True)
    v = torch.randn(B, H, K, D, device = device, requires_grad = True)
    # broadcast bias (1, H, 1, K) tests atomic_add path with grad_mask_bias
    bias = torch.randn(1, H, 1, K, device = device, requires_grad = True)
    gm_b = GradMask.reversal(GradMask.block(0, 12, 5, 25), scale = 0.4)

    _compare_flash_vs_eager(
        lambda q_, k_, v_, b_: triton_flash_attention(q_, k_, v_, attn_bias = b_, grad_mask_bias = gm_b),
        lambda q_, k_, v_, b_: Attend(flash = False)(q_, k_, v_, attn_bias = b_, grad_mask_bias = gm_b)[0],
        [q, k, v, bias],
    )

    # dropout with row reversal: exact scaling on dQ rows
    g = torch.randn(B, H, Q, D, device = device)
    torch.manual_seed(777)
    o_u = triton_flash_attention(q, k, v, dropout_p = 0.25)
    dq_u, = torch.autograd.grad((o_u * g).sum(), (q,))

    torch.manual_seed(777)
    o_m = triton_flash_attention(q, k, v, dropout_p = 0.25, grad_mask = GradMask.reversal(GradMask.rows(0, 11), scale = 0.5))
    dq_m, = torch.autograd.grad((o_m * g).sum(), (q,))

    expected_dq = dq_u.clone()
    expected_dq[:, :, :11] *= -0.5
    torch.testing.assert_close(dq_m, expected_dq, atol = 1e-4, rtol = 1e-4)


@pytest.mark.parametrize('device_str,flash_fn', FLASH_BACKENDS, ids = [b[0] for b in FLASH_BACKENDS])
@pytest.mark.parametrize('use_talking_heads', [False, True])
def test_grad_mask_higher_order_ad_and_jvp(device_str, flash_fn, use_talking_heads):
    _disable_tf32()
    torch.manual_seed(13)
    device = torch.device(device_str)
    B, H, Q, K, D = 2, 3, 17, 21, 16

    q = torch.randn(B, H, Q, D, device = device, requires_grad = True)
    k = torch.randn(B, H, K, D, device = device, requires_grad = True)
    v = torch.randn(B, H, K, D, device = device, requires_grad = True)
    gm_q = GradMask.reversal(GradMask.rows(0, 8), scale = 0.6)
    gm_k = GradMask.damp(GradMask.cols(4, 15), 0.25)
    gm_v = GradMask.insulate(9, 17)
    gm_b = GradMask.stop(GradMask.block(0, 9, 0, 11))

    m_f = Attend(flash = True, pre_talking_heads = use_talking_heads, post_talking_heads = use_talking_heads, heads = H).to(device)
    with torch.no_grad():
        for p in m_f.parameters():
            p.add_(0.2 * torch.randn_like(p))
    m_e = Attend(flash = False, pre_talking_heads = use_talking_heads, post_talking_heads = use_talking_heads, heads = H).to(device)
    m_e.load_state_dict(m_f.state_dict())

    params_f = (q, k, v, *m_f.parameters())
    params_e = (q, k, v, *m_e.parameters())
    g_out = torch.randn(B, H, Q, D, device = device)

    o_f, _ = m_f(q, k, v, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_b)
    o_e, _ = m_e(q, k, v, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_b)

    g1_f = torch.autograd.grad((o_f * g_out).sum(), params_f, create_graph = True)
    g1_e = torch.autograd.grad((o_e * g_out).sum(), params_e, create_graph = True)
    for a, b in zip(g1_f, g1_e):
        torch.testing.assert_close(a, b, atol = 5e-4, rtol = 5e-4)

    w2 = [torch.randn_like(x) for x in g1_f]
    g2_f = torch.autograd.grad(sum((a * b).sum() for a, b in zip(g1_f, w2)), params_f)
    g2_e = torch.autograd.grad(sum((a * b).sum() for a, b in zip(g1_e, w2)), params_e)
    for a, b in zip(g2_f, g2_e):
        torch.testing.assert_close(a, b, atol = 1e-3, rtol = 1e-3)

    # forward-mode JVP check
    tq, tk, tv = torch.randn_like(q), torch.randn_like(k), torch.randn_like(v)
    _, jvp_f = torch.func.jvp(
        lambda q_, k_, v_: m_f(q_, k_, v_, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_b)[0],
        (q.detach(), k.detach(), v.detach()),
        (tq, tk, tv),
    )
    _, jvp_e = torch.func.jvp(
        lambda q_, k_, v_: m_e(q_, k_, v_, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_b)[0],
        (q.detach(), k.detach(), v.detach()),
        (tq, tk, tv),
    )
    torch.testing.assert_close(jvp_f, jvp_e, atol = 5e-4, rtol = 5e-4)


@pytest.mark.parametrize('device_str,flash_fn', FLASH_BACKENDS, ids = [b[0] for b in FLASH_BACKENDS])
def test_grad_mask_all_axis_tracks_and_learned_distance_higher_order(device_str, flash_fn):
    _disable_tf32()
    torch.manual_seed(31)
    device = torch.device(device_str)
    B, H, Q, K, D = 2, 4, 15, 19, 16

    q = torch.randn(B, H, Q, D, device = device, requires_grad = True)
    k = torch.randn(B, H, K, D, device = device, requires_grad = True)
    v = torch.randn(B, H, K, D, device = device, requires_grad = True)

    # Exercise unified GM_OP_TRACK_MASK & GM_OP_PUSH_TRACK across all 4 axes (row, col, head, batch)
    row_b = torch.rand(B, Q, device = device) > 0.4
    col_b = torch.rand(B, H, K, device = device) > 0.4
    head_b = torch.tensor([True, False, True, True], device = device)
    batch_b = torch.tensor([True, False], device = device)
    row_w = torch.randn(B, H, Q, device = device)
    col_w = torch.randn(K, device = device)
    head_w = torch.tensor([0.5, -0.25, 1.0, 0.75], device = device)
    batch_w = torch.tensor([0.8, -0.6], device = device)

    gm_q = (GradMask.rows(row_b) & GradMask.cols(col_b)) | (GradMask.heads(head_b) & GradMask.batches(batch_b))
    gm_k = GradMask.rows(row_w) * GradMask.cols(col_w) + GradMask.heads(head_w) * GradMask.batches(batch_w)
    gm_v = GradMask.rows([0, 3, -1]) | GradMask.cols([1, 5, 10]) | GradMask.heads([0, 2]) | GradMask.batches([1])

    _compare_flash_vs_eager(
        lambda q_, k_, v_: flash_fn(q_, k_, v_, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v),
        lambda q_, k_, v_: Attend(flash = False)(q_, k_, v_, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v)[0],
        [q, k, v],
    )

    # Pure functional LearnedDistanceMLP + asymmetric GradMask: 2nd-order AD & JVP (both fusable & custom nn.Module)
    class CustomDistMLP(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Linear(dim, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
        def forward(self, diff):
            return self.net(diff)

    g_out = torch.randn(B, H, Q, D, device = device)
    for mlp_mod in (LearnedDistanceAttend(heads = H, dim_head = D, flash = False).to(device), Attend(flash = False).to(device)):
        custom = CustomDistMLP(D).to(device) if isinstance(mlp_mod, Attend) else None
        extra_kw = dict(learned_distance_mlp = custom) if custom is not None else {}
        mod_params = tuple((custom if custom is not None else mlp_mod).parameters())

        q1 = q.detach().clone().requires_grad_(True)
        k1 = k.detach().clone().requires_grad_(True)
        v1 = v.detach().clone().requires_grad_(True)
        out = mlp_mod(q1, k1, v1, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = GradMask.const(0.5), **extra_kw)[0]
        g1 = torch.autograd.grad((out * g_out).sum(), (q1, k1, v1, *mod_params), create_graph = True)
        g2 = torch.autograd.grad(sum(t.square().sum() for t in g1), (q1, k1, v1, *mod_params))
        assert all(torch.isfinite(t).all() for t in (*g1, *g2))

        tq, tk, tv = torch.randn_like(q), torch.randn_like(k), torch.randn_like(v)
        _, jvp_out = torch.func.jvp(
            lambda q_, k_, v_: mlp_mod(q_, k_, v_, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = GradMask.const(0.5), **extra_kw)[0],
            (q.detach(), k.detach(), v.detach()),
            (tq, tk, tv),
        )
        assert torch.isfinite(jvp_out).all()


@pytest.mark.parametrize('device_str,flash_fn', FLASH_BACKENDS, ids = [b[0] for b in FLASH_BACKENDS])
def test_grad_mask_large_seq_on_memory_backward(device_str, flash_fn):
    torch.manual_seed(0)
    device = torch.device(device_str)
    B, H, N, D = 1, 2, 2048, 32
    q = torch.randn(B, H, N, D, device = device, dtype = torch.float16, requires_grad = True)
    k = torch.randn(B, H, N, D, device = device, dtype = torch.float16, requires_grad = True)
    v = torch.randn(B, H, N, D, device = device, dtype = torch.float16, requires_grad = True)
    gm = GradMask.reversal(GradMask.block(0, 4, 4, N), scale = 0.5)
    out = flash_fn(q, k, v, grad_mask_k = gm, grad_mask_v = gm)
    out.sum().backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()


# =============================================================================
# 3. End-to-End Model & Wrapper Integration Tests
# =============================================================================

@pytest.mark.parametrize('device_str,_', FLASH_BACKENDS, ids = [b[0] for b in FLASH_BACKENDS])
def test_grad_mask_model_wrappers(device_str, _):
    _disable_tf32()
    torch.manual_seed(21)
    device = torch.device(device_str)

    gm_enc = GradMask.reversal(GradMask.block(0, 4, 4, 16), scale = 0.5)

    # Encoder with num_mem_kv + add_zero_kv (tests nested pad_cols)
    enc_f = Encoder(dim = 64, depth = 2, heads = 4, attn_flash = True, attn_num_mem_kv = 2, attn_add_zero_kv = True).to(device)
    enc_e = Encoder(dim = 64, depth = 2, heads = 4, attn_flash = False, attn_num_mem_kv = 2, attn_add_zero_kv = True).to(device)
    enc_e.load_state_dict(enc_f.state_dict())
    x = torch.randn(2, 16, 64, device = device, requires_grad = True)
    _compare_flash_vs_eager(
        lambda x_: enc_f(x_, grad_mask_k = gm_enc, grad_mask_v = gm_enc),
        lambda x_: enc_e(x_, grad_mask_k = gm_enc, grad_mask_v = gm_enc),
        [x],
        params_flash = list(enc_f.parameters()),
        params_eager = list(enc_e.parameters()),
    )

    # Decoder with cross_attn_grad_mask exact zero check
    dec_f = Decoder(dim = 64, depth = 2, heads = 4, cross_attend = True, attn_flash = True).to(device)
    dec_e = Decoder(dim = 64, depth = 2, heads = 4, cross_attend = True, attn_flash = False).to(device)
    dec_e.load_state_dict(dec_f.state_dict())
    ctx = torch.randn(2, 12, 64, device = device, requires_grad = True)
    gm_cross = GradMask.stop(GradMask.cols(0, 6))
    _compare_flash_vs_eager(
        lambda x_, c_: dec_f(x_, context = c_, grad_mask = gm_enc, cross_attn_grad_mask_k = gm_cross, cross_attn_grad_mask_v = gm_cross),
        lambda x_, c_: dec_e(x_, context = c_, grad_mask = gm_enc, cross_attn_grad_mask_k = gm_cross, cross_attn_grad_mask_v = gm_cross),
        [x, ctx],
        params_flash = list(dec_f.parameters()),
        params_eager = list(dec_e.parameters()),
    )
    ctx_chk = ctx.detach().clone().requires_grad_(True)
    dec_f(x.detach(), context = ctx_chk, cross_attn_grad_mask_k = gm_cross, cross_attn_grad_mask_v = gm_cross).sum().backward()
    assert ctx_chk.grad[:, :6].abs().max().item() == 0.0

    # TransformerWrapper forwarding
    tw_f = TransformerWrapper(num_tokens = 32, max_seq_len = 16, attn_layers = Encoder(dim = 64, depth = 2, heads = 4, attn_flash = True)).to(device)
    tw_e = TransformerWrapper(num_tokens = 32, max_seq_len = 16, attn_layers = Encoder(dim = 64, depth = 2, heads = 4, attn_flash = False)).to(device)
    tw_e.load_state_dict(tw_f.state_dict())
    toks = torch.randint(0, 32, (2, 16), device = device)
    _compare_flash_vs_eager(
        lambda: tw_f(toks, grad_mask_k = gm_enc, grad_mask_v = gm_enc),
        lambda: tw_e(toks, grad_mask_k = gm_enc, grad_mask_v = gm_enc),
        [],
        params_flash = list(tw_f.parameters()),
        params_eager = list(tw_e.parameters()),
    )

    # JointAttention with Pi-Zero style insulation
    ja_f = JointAttention(Attention(dim = 64, heads = 4, flash = True), Attention(dim = 64, heads = 4, flash = True)).to(device)
    ja_e = JointAttention(Attention(dim = 64, heads = 4, flash = False), Attention(dim = 64, heads = 4, flash = False)).to(device)
    ja_e.load_state_dict(ja_f.state_dict())
    a = torch.randn(2, 6, 64, device = device, requires_grad = True)
    b = torch.randn(2, 10, 64, device = device, requires_grad = True)
    gm_ja = GradMask.insulate(0, 6)
    _compare_flash_vs_eager(
        lambda a_, b_: torch.cat(ja_f((a_, b_), grad_mask = gm_ja), dim = 1),
        lambda a_, b_: torch.cat(ja_e((a_, b_), grad_mask = gm_ja), dim = 1),
        [a, b],
        params_flash = list(ja_f.parameters()),
        params_eager = list(ja_e.parameters()),
    )

    # Specialized Attend subclasses: HyperbolicAttend, LearnedDistanceAttend, LucidAttend
    gm_q = GradMask.reversal(GradMask.rows(0, 8), scale = 0.6)
    gm_k = GradMask.damp(GradMask.cols(4, 14), 0.25)
    gm_v = GradMask.insulate(8, 16)
    q = torch.randn(2, 4, 16, 16, device = device, requires_grad = True)
    k = torch.randn(2, 4, 16, 16, device = device, requires_grad = True)
    v = torch.randn(2, 4, 16, 16, device = device, requires_grad = True)

    for mk in (
        lambda f: HyperbolicAttend(flash = f, curvature = 0.5).to(device),
        lambda f: LearnedDistanceAttend(heads = 4, dim_head = 16, flash = f).to(device),
        lambda f: LucidAttend(flash = f).to(device),
    ):
        mf, me = mk(True), mk(False)
        me.load_state_dict(mf.state_dict())
        _compare_flash_vs_eager(
            lambda q_, k_, v_: mf(q_, k_, v_, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v)[0],
            lambda q_, k_, v_: me(q_, k_, v_, grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v)[0],
            [q, k, v],
            params_flash = list(mf.parameters()),
            params_eager = list(me.parameters()),
        )


# =============================================================================
# 4. Phase 1 Kernel Audit Regression Tests
# =============================================================================

@pytest.mark.parametrize('device_str,flash_fn', FLASH_BACKENDS, ids = [b[0] for b in FLASH_BACKENDS])
def test_neg_inf_sink_logits_no_nan_or_phantom_mass(device_str, flash_fn):
    torch.manual_seed(0)
    device = torch.device(device_str)
    q = torch.randn(2, 4, 16, 32, device = device, requires_grad = True)
    k = torch.randn(2, 4, 16, 32, device = device, requires_grad = True)
    v = torch.randn(2, 4, 16, 32, device = device, requires_grad = True)
    sink = torch.full((2, 4, 16), float('-inf'), device = device)

    o_sink = flash_fn(q, k, v, sink_logits = sink)
    o_plain = flash_fn(q, k, v)
    assert torch.isfinite(o_sink).all()
    torch.testing.assert_close(o_sink, o_plain, atol = 1e-5, rtol = 1e-5)

    g = torch.randn_like(o_sink)
    g_sink = torch.autograd.grad((o_sink * g).sum(), (q, k, v))
    g_plain = torch.autograd.grad((o_plain * g).sum(), (q, k, v))
    for a, b in zip(g_sink, g_plain):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol = 1e-4, rtol = 1e-4)


@pytest.mark.parametrize('device_str,flash_fn', FLASH_BACKENDS, ids = [b[0] for b in FLASH_BACKENDS])
def test_empty_batch_and_seq_no_crash(device_str, flash_fn):
    device = torch.device(device_str)
    for shape_q, shape_k in [((0, 4, 16, 32), (0, 4, 16, 32)), ((2, 4, 0, 32), (2, 4, 16, 32)), ((2, 4, 16, 32), (2, 4, 0, 32))]:
        q = torch.randn(*shape_q, device = device, requires_grad = True)
        k = torch.randn(*shape_k, device = device, requires_grad = True)
        v = torch.randn(*shape_k, device = device, requires_grad = True)
        out = flash_fn(q, k, v)
        assert out.shape == shape_q
        out.sum().backward()


def test_hyperbolic_attend_tensor_curvature_and_intermediates():
    curv = torch.tensor([0.2, 0.5, 0.8, 1.1])
    attn = HyperbolicAttend(flash = False, curvature = curv, learned_curvature = True, heads = 4)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    v = torch.randn(2, 4, 8, 16)
    out, inter = attn(q, k, v, return_intermediates = True)
    assert out.shape == q.shape and inter.qk_similarities is not None
    out.sum().backward()
    assert attn.raw_curvature.grad is not None and attn.raw_curvature.grad.shape == (4,)


def test_dual_rotary_xpos_non_dot_cutoff_rejected():
    freqs = torch.randn(1, 8, 16)
    xpos = torch.full((1, 8, 16), 1.5)
    span = torch.zeros(1, 8, dtype = torch.int32)
    dual = DualRotaryPosEmb((freqs, xpos), (freqs, xpos), (freqs, 1.0), (freqs, 1.0), span, span)
    with pytest.raises(AssertionError):
        assert_valid_pos_cutoff(4, causal = True, score_mode = SCORE_MODE_EUCLIDEAN, dual_rotary_pos_emb = dual)


def test_eval_jvp_via_vjp_mixed_precision():
    x = torch.randn(4, 8, dtype = torch.float16)
    t = torch.randn_like(x)
    fn = lambda z: (z.float() ** 2).to(torch.float16)
    out = fn(x)
    jvp = eval_jvp_via_vjp(fn, (x,), (t,), out)
    torch.testing.assert_close(jvp, (2.0 * x.float() * t.float()).to(torch.float16), atol = 1e-2, rtol = 1e-2)


def test_lucid_decode_edge_cases():
    torch.manual_seed(0)
    for kw in (dict(causal = True, cog_signed = True), dict(causal = True, l2_distance = True)):
        mod = LucidAttend(flash = False, **kw)
        q = torch.randn(1, 2, 1, 16)
        k = torch.randn(1, 2, 6, 16)
        v = torch.randn(1, 2, 6, 16)
        out_dec, y_new = mod.decode(q, k[:, :, -1:], v[:, :, -1:], k[:, :, :-1], v[:, :, :-1])
        assert out_dec.shape == q.shape and y_new.shape == k[:, :, -1:].shape

    mod = LucidAttend(flash = False, causal = True)
    q0 = torch.randn(1, 2, 0, 16)
    k0 = torch.randn(1, 2, 0, 16)
    kp = torch.randn(1, 2, 5, 16)
    yp = torch.randn(1, 2, 5, 16)
    o0, y0 = mod.decode(q0, k0, k0, kp, yp)
    assert o0.shape == q0.shape and y0.shape == k0.shape
