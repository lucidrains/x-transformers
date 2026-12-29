import math

import torch
from torch import nn

from x_transformers.dpo import DPO

def test_long_half_precision_responses_have_finite_loss_and_gradients():
    # Each selected token has log probability near -18. The sum over 4096 tokens overflows float16.
    logits = torch.tensor([[18., 0., 0.]] * 3, dtype = torch.float16)
    policy = nn.Embedding.from_pretrained(logits, freeze = False)
    dpo = DPO(policy)

    preferred = torch.ones((1, 4097), dtype = torch.long)
    unpreferred = torch.full_like(preferred, 2)
    preferred[:, 0] = unpreferred[:, 0] = 0
    prompt_mask = torch.zeros_like(preferred, dtype = torch.bool)
    prompt_mask[:, 0] = True

    loss = dpo(preferred, unpreferred, prompt_mask = prompt_mask)

    # Before the first update, the policy and reference are identical.
    assert math.isclose(loss.item(), math.log(2), rel_tol = 1e-5)
    loss.backward()
    assert torch.isfinite(policy.weight.grad).all()
    assert policy.weight.grad.abs().sum() > 0
