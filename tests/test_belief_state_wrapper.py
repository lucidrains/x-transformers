import torch

from x_transformers.x_transformers import TransformerWrapper, Decoder
from x_transformers.belief_state_wrapper import BeliefStateWrapper

# helpers

def make_wrapper(**kwargs):
    decoder = TransformerWrapper(
        num_tokens = 32,
        max_seq_len = 16,
        attn_layers = Decoder(
            dim = 64,
            depth = 1,
            heads = 4
        )
    )

    return BeliefStateWrapper(decoder, **kwargs)

def rand_seq():
    return torch.randint(0, 32, (2, 8))

# tests

def test_loss_weight_by_fb_indices_is_honored():
    # regression: with the default `backward_ar_loss_weight = 1.`, the callable used to be silently ignored

    torch.manual_seed(0)
    wrapper = make_wrapper().eval()

    seq = rand_seq()

    # zero weights must zero out the loss

    zero_loss = wrapper(
        seq,
        loss_weight_by_fb_indices = lambda fb_pairs: torch.zeros(fb_pairs.shape[0])
    )

    assert zero_loss.item() == 0.

    # ones weights must reproduce the unweighted loss (no ignored labels with `lens = None`)

    unweighted_loss = wrapper(seq)

    ones_loss = wrapper(
        seq,
        loss_weight_by_fb_indices = lambda fb_pairs: torch.ones(fb_pairs.shape[0])
    )

    assert torch.allclose(unweighted_loss, ones_loss)

def test_loss_weight_by_fb_indices_per_direction():
    # the (num_pairs, 2) branch of the weighting block, one weight per direction

    torch.manual_seed(0)
    wrapper = make_wrapper().eval()

    seq = rand_seq()

    unweighted_loss = wrapper(seq)

    ones_loss = wrapper(
        seq,
        loss_weight_by_fb_indices = lambda fb_pairs: torch.ones(fb_pairs.shape[0], 2)
    )

    assert torch.allclose(unweighted_loss, ones_loss)

    zero_loss = wrapper(
        seq,
        loss_weight_by_fb_indices = lambda fb_pairs: torch.zeros(fb_pairs.shape[0], 2)
    )

    assert zero_loss.item() == 0.

def test_backward_ar_loss_weight_unchanged():
    # existing behavior with `backward_ar_loss_weight != 1.` must be preserved

    torch.manual_seed(0)
    wrapper = make_wrapper(backward_ar_loss_weight = 0.5).eval()

    seq = rand_seq()

    loss = wrapper(seq)

    assert loss.ndim == 0
    assert torch.isfinite(loss)

    # a ones-weight callable must not change the already-weighted loss

    ones_loss = wrapper(
        seq,
        loss_weight_by_fb_indices = lambda fb_pairs: torch.ones(fb_pairs.shape[0])
    )

    assert torch.allclose(loss, ones_loss)

    zero_loss = wrapper(
        seq,
        loss_weight_by_fb_indices = lambda fb_pairs: torch.zeros(fb_pairs.shape[0])
    )

    assert zero_loss.item() == 0.

def copy_shared_weights(dst, src):
    dst.forward_decoder.load_state_dict(src.forward_decoder.state_dict())
    dst.backward_decoder.load_state_dict(src.backward_decoder.state_dict())
    dst.suffix_token.data.copy_(src.suffix_token.data)
    dst.text_head.load_state_dict(src.text_head.state_dict())
    if dst.to_distance_logits is not None:
        dst.to_distance_logits.load_state_dict(src.to_distance_logits.state_dict())

def test_pred_distance_loss_unaffected_by_backward_weight():
    # regression: pred_dist_loss used to be scaled by (1 + backward_ar_loss_weight) / 2

    torch.manual_seed(0)
    dist_ref = make_wrapper(pred_distance = True, pred_distance_loss_weight = 2.).eval()
    nodist_ref = make_wrapper(pred_distance = False).eval()
    copy_shared_weights(nodist_ref, dist_ref)

    seq = rand_seq()
    lens = torch.tensor([8, 4])
    expected_dist = dist_ref(seq) - nodist_ref(seq)
    expected_lens_dist = dist_ref(seq, lens = lens) - nodist_ref(seq, lens = lens)

    dist_ref.zero_grad()
    dist_ref(seq).backward()
    ref_grad = dist_ref.to_distance_logits[-1].weight.grad.clone()

    for bwd_weight in (0., 0.5, 3.):
        dist_w = make_wrapper(backward_ar_loss_weight = bwd_weight, pred_distance = True, pred_distance_loss_weight = 2.).eval()
        copy_shared_weights(dist_w, dist_ref)
        nodist_w = make_wrapper(backward_ar_loss_weight = bwd_weight, pred_distance = False).eval()
        copy_shared_weights(nodist_w, dist_ref)

        assert torch.allclose(dist_w.loss_weights, torch.tensor([1., bwd_weight]))
        assert torch.allclose(dist_w(seq) - nodist_w(seq), expected_dist)
        assert torch.allclose(dist_w(seq, lens = lens) - nodist_w(seq, lens = lens), expected_lens_dist)

        dist_w.zero_grad()
        dist_w(seq).backward()
        assert torch.allclose(dist_w.to_distance_logits[-1].weight.grad, ref_grad)

def test_pred_distance_loss_unaffected_by_fb_pair_weights():
    # regression: pred_dist_loss used to be multiplied by loss_weight_by_fb_indices (and zeroed out when weights are 0)

    torch.manual_seed(0)
    dist_w = make_wrapper(backward_ar_loss_weight = 0.5, pred_distance = True, pred_distance_loss_weight = 2.).eval()
    nodist_w = make_wrapper(backward_ar_loss_weight = 0.5, pred_distance = False).eval()
    copy_shared_weights(nodist_w, dist_w)

    seq = rand_seq()
    expected_dist = dist_w(seq) - nodist_w(seq)

    zero_loss = dist_w(seq, loss_weight_by_fb_indices = lambda fb_pairs: torch.zeros(fb_pairs.shape[0]))
    assert torch.allclose(zero_loss, expected_dist)

    weighted_dist = dist_w(seq, loss_weight_by_fb_indices = lambda fb_pairs: torch.linspace(0.5, 2.5, fb_pairs.shape[0]))
    weighted_nodist = nodist_w(seq, loss_weight_by_fb_indices = lambda fb_pairs: torch.linspace(0.5, 2.5, fb_pairs.shape[0]))
    assert torch.allclose(weighted_dist - weighted_nodist, expected_dist)

    weighted_dist_2d = dist_w(seq, loss_weight_by_fb_indices = lambda fb_pairs: torch.tensor([0.2, 2.8]).repeat(fb_pairs.shape[0], 1))
    weighted_nodist_2d = nodist_w(seq, loss_weight_by_fb_indices = lambda fb_pairs: torch.tensor([0.2, 2.8]).repeat(fb_pairs.shape[0], 1))
    assert torch.allclose(weighted_dist_2d - weighted_nodist_2d, expected_dist)

    # pred_distance_loss_weight = 0. must remain a no-op under loss weighting

    zero_w = make_wrapper(backward_ar_loss_weight = 0.5, pred_distance = True, pred_distance_loss_weight = 0.).eval()
    copy_shared_weights(zero_w, dist_w)
    assert torch.allclose(
        zero_w(seq, loss_weight_by_fb_indices = lambda fb_pairs: torch.full((fb_pairs.shape[0],), 2.5)),
        nodist_w(seq, loss_weight_by_fb_indices = lambda fb_pairs: torch.full((fb_pairs.shape[0],), 2.5))
    )

    # gradients into the distance head must match regardless of text loss weights

    dist_w.zero_grad()
    dist_w(seq).backward()
    ref_grad = dist_w.to_distance_logits[-1].weight.grad.clone()

    dist_w.zero_grad()
    dist_w(seq, loss_weight_by_fb_indices = lambda fb_pairs: torch.full((fb_pairs.shape[0],), 2.5)).backward()
    assert torch.allclose(dist_w.to_distance_logits[-1].weight.grad, ref_grad)
