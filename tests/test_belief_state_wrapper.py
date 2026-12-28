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
