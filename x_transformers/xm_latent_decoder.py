from __future__ import annotations

import math
from random import random, randrange
from typing import Callable, Sequence

import torch
from torch import nn, Tensor, cat
import torch.nn.functional as F
from torch.nn import Module

from einops import rearrange, repeat, reduce
from torch_einops_utils import temp_eval, batched_index_select, masked_mean, and_masks, cross_entropy

from x_transformers.autoregressive_wrapper import AutoregressiveWrapper

# helpers

def exists(v):
    return v is not None

def default(*args):
    for arg in args:
        if exists(arg):
            return arg

def cast_tuple(t, length = 1):
    return t if isinstance(t, (tuple, list)) else ((t,) * length)

# K-antithetic Gaussian noise - Jia et al. https://arxiv.org/abs/2506.06185

def sample_candidate_latents(
    batch: int,
    candidates: int,
    dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    antithetic = True
) -> Tensor:
    noise = torch.randn((batch, candidates, dim), device = device)

    if antithetic and candidates > 1:
        noise = (noise - noise.mean(dim = 1, keepdim = True)) * math.sqrt(candidates / (candidates - 1))

    return noise.to(dtype)

# winner callback helpers

def lowest_loss_winner_fn(losses: Tensor, intermediates = None) -> Tensor:
    return losses.argmin(dim = -1)

# main class

class XMLatentDecoder(Module):
    """
    Latent Variable Decoder based on Explorative Modeling (Forward XM)
    by Alexi Gladstone et al. (https://arxiv.org/abs/2607.27372)
    and Lei Yang (https://arxiv.org/abs/2401.00036).
    """

    def __init__(
        self,
        net: Module,
        num_latents = 4,
        dim = None,
        latent_dim = None,
        candidates = 2,
        max_batch_size = None,
        ignore_index = -100,
        latent_drop_prob = 0.,
        always_latent_proj = False,
        repulsive_loss_weight = 0.,
        antithetic_noise = True,
        winner_fn: Callable | Sequence[Callable] = lowest_loss_winner_fn,
        winner_fns: Sequence[Callable] | None = None
    ):
        super().__init__()
        assert num_latents >= 1, 'num_latents must be at least 1'
        assert candidates >= 1, 'candidates must be at least 1'

        self.net = net
        self.candidates = candidates
        self.max_batch_size = max_batch_size
        self.ignore_index = ignore_index
        self.antithetic_noise = antithetic_noise

        dim = default(dim, net.attn_layers.dim)
        latent_dim = default(latent_dim, dim)

        self.dim = dim
        self.latent_dim = latent_dim
        self.num_latents = num_latents
        self.latent_drop_prob = latent_drop_prob

        has_latent_proj = latent_dim != dim or always_latent_proj
        self.latent_proj = nn.Linear(latent_dim, dim) if has_latent_proj else nn.Identity()

        # repulsive loss force between candidate distributions

        self.repulsive_loss_weight = repulsive_loss_weight

        winner_fns = cast_tuple(default(winner_fns, winner_fn), num_latents)
        assert len(winner_fns) == num_latents, f'winner_fns length ({len(winner_fns)}) must match num_latents ({num_latents})'
        self.winner_fns = tuple(winner_fns)

    @property
    def max_seq_len(self):
        return self.net.max_seq_len

    @property
    def dtype(self) -> torch.dtype:
        param = next(self.parameters(), None)
        return param.dtype if exists(param) else torch.float32

    def init_latents(
        self,
        latents: Tensor | Sequence[Tensor | None] | None,
        batch: int,
        device = None
    ) -> Tensor:
        dtype = self.dtype

        if not exists(latents):
            return torch.randn(batch, self.num_latents, self.latent_dim, device = device, dtype = dtype)

        # a specific latent or None can be given for each slot, with None randomly initialized

        if not isinstance(latents, (tuple, list)):
            return latents.to(device = device, dtype = dtype)

        assert len(latents) == self.num_latents, f'latents length ({len(latents)}) must match num_latents ({self.num_latents})'

        ref = default(*latents)
        device, dtype = (ref.device, ref.dtype) if exists(ref) else (device, dtype)

        latents = [
            latent if exists(latent) else torch.randn(batch, self.latent_dim, device = device, dtype = dtype)
            for latent in latents
        ]
        return torch.stack(latents, dim = 1)

    @temp_eval
    @torch.no_grad()
    def generate(
        self,
        start_tokens: Tensor,
        seq_len: int,
        latents: Tensor | Sequence[Tensor | None] | None = None,
        **kwargs
    ) -> Tensor:
        batch, device = start_tokens.shape[0], start_tokens.device

        latents = self.init_latents(latents, batch, device = device)
        latent_cond = self.latent_proj(latents)

        auto_wrapper = AutoregressiveWrapper(self.net)
        return auto_wrapper.generate(start_tokens, seq_len, prepend_embeds = latent_cond, excise_prepend_embeds = True, **kwargs)

    @temp_eval
    @torch.no_grad()
    def generate_with_candidate_latents(
        self,
        start_tokens: Tensor,
        seq_len: int,
        winner_fn: Callable | Sequence[Callable] | None = None,
        winner_fns: Sequence[Callable] | None = None,
        candidates: int | None = None,
        max_batch_size: int | None = None,
        latents: Tensor | Sequence[Tensor | None] | None = None,
        active_latent_index: int | None = None,
        antithetic_noise: bool | None = None,
        return_best_latents = False,
        **kwargs
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        passed_winner_fns = default(winner_fns, winner_fn)
        is_seq_winners = isinstance(passed_winner_fns, (tuple, list))
        winner_fns = cast_tuple(default(passed_winner_fns, self.winner_fns), self.num_latents)

        batch, device = start_tokens.shape[0], start_tokens.device
        latents = self.init_latents(latents, batch, device = device)

        # a single winner fn selects winners for the first latent, while a sequence sweeps all latents

        latent_indices = [active_latent_index] if exists(active_latent_index) else (range(self.num_latents) if is_seq_winners else [0])
        all_winners = []

        for latent_idx in latent_indices:
            candidate_logits, candidate_latents = self(
                start_tokens,
                latents = latents,
                candidates = candidates,
                max_batch_size = max_batch_size,
                active_latent_index = latent_idx,
                antithetic_noise = antithetic_noise,
                return_loss = False,
                **kwargs
            )

            winner = winner_fns[latent_idx](candidate_logits)
            if winner.ndim > 1:
                winner = winner.argmax(dim = -1)

            all_winners.append(winner)
            latents = batched_index_select(candidate_latents, winner, dim = 1)

        out = self.generate(start_tokens = start_tokens, seq_len = seq_len, latents = latents, **kwargs)

        if not return_best_latents:
            return out

        winner_result = all_winners[0] if len(all_winners) == 1 else torch.stack(all_winners, dim = -1)
        return out, (candidate_latents, winner_result)

    def forward(
        self,
        seq: Tensor,
        latents: Tensor | Sequence[Tensor | None] | None = None,
        candidates = None,
        max_batch_size = None,
        latent_drop_prob = None,
        return_loss = True,
        repulsive_loss_weight = None,
        antithetic_noise: bool | None = None,
        mask: Tensor | None = None,
        winner_fn: Callable | Sequence[Callable] | None = None,
        winner_fns: Sequence[Callable] | None = None,
        active_latent_index: int | None = None,
        **kwargs
    ):
        candidates = default(candidates, self.candidates)
        max_batch_size = default(max_batch_size, self.max_batch_size)
        latent_drop_prob = default(latent_drop_prob, self.latent_drop_prob)
        repulsive_loss_weight = default(repulsive_loss_weight, self.repulsive_loss_weight)
        antithetic_noise = default(antithetic_noise, self.antithetic_noise)

        assert candidates >= 1, 'candidates must be at least 1'

        winner_fns = cast_tuple(default(winner_fns, winner_fn, self.winner_fns), self.num_latents)
        active_latent_index = default(active_latent_index, randrange(self.num_latents))
        assert 0 <= active_latent_index < self.num_latents

        winner_fn = winner_fns[active_latent_index]
        batch, device = seq.shape[0], seq.device

        # autoregressive sequence targets

        if return_loss:
            seq, labels = seq[:, :-1], seq[:, 1:]
            input_mask = mask[:, :-1] if exists(mask) else None
            target_mask = mask[:, 1:] if exists(mask) else None
            loss_mask = and_masks((target_mask, labels != self.ignore_index))
        else:
            input_mask = mask
            loss_mask = None

        # maybe drop latents during training

        if return_loss and self.training and latent_drop_prob > 0. and random() < latent_drop_prob:
            logits = self.net(seq, mask = input_mask, **kwargs)
            loss = cross_entropy(logits, labels, class_dim = -1, reduction = 'none', ignore_index = self.ignore_index)
            return masked_mean(loss, loss_mask)

        # initialize latents and sample candidates for the active slot

        latents = self.init_latents(latents, batch, device = device)
        assert latents.ndim in (3, 4), 'latents must be 3D (b, n, d) or 4D (b, k, n, d)'

        if latents.ndim == 3:
            latents = repeat(latents, 'b n d -> b k n d', k = candidates).clone()
            latents[:, :, active_latent_index] = sample_candidate_latents(
                batch, candidates, self.latent_dim, device = device, dtype = latents.dtype, antithetic = antithetic_noise
            )
        else:
            assert latents.shape[1] == candidates, f'latents candidates ({latents.shape[1]}) must match candidates ({candidates})'

        latent_cond = self.latent_proj(rearrange(latents, 'b k n d -> (b k) n d'))

        # expand inputs K times and evaluate in chunks

        total = batch * candidates
        chunk_size = default(max_batch_size, total)
        assert chunk_size >= 1

        seq_candidates = repeat(seq, 'b ... -> (b k) ...', k = candidates)
        labels_candidates = repeat(labels, 'b ... -> (b k) ...', k = candidates) if return_loss else None
        input_mask_candidates = repeat(input_mask, 'b ... -> (b k) ...', k = candidates) if exists(input_mask) else None
        loss_mask_candidates = repeat(loss_mask, 'b ... -> (b k) ...', k = candidates) if exists(loss_mask) else None

        calc_repulsion = return_loss and repulsive_loss_weight > 0. and candidates > 1
        needs_intermediates = return_loss and winner_fn is not lowest_loss_winner_fn
        collect_logits = not return_loss or calc_repulsion or needs_intermediates

        losses, all_logits, all_intermediates = [], [], []

        for start in range(0, total, chunk_size):
            chunk = slice(start, start + chunk_size)

            chunk_kwargs = kwargs.copy()
            if exists(input_mask_candidates):
                chunk_kwargs['mask'] = input_mask_candidates[chunk]

            net_out = self.net(
                seq_candidates[chunk],
                prepend_embeds = latent_cond[chunk],
                excise_prepend_embeds = True,
                return_intermediates = needs_intermediates,
                **chunk_kwargs
            )

            logits, intermediates = net_out if needs_intermediates else (net_out, None)

            if needs_intermediates:
                all_intermediates.append(intermediates)

            if collect_logits:
                all_logits.append(logits)

            if not return_loss:
                continue

            loss = cross_entropy(logits, labels_candidates[chunk], class_dim = -1, reduction = 'none', ignore_index = self.ignore_index)
            losses.append(masked_mean(loss, mask = loss_mask_candidates[chunk], dim = -1))

        if collect_logits:
            candidate_logits = rearrange(cat(all_logits), '(b k) ... -> b k ...', b = batch, k = candidates)

        if not return_loss:
            return candidate_logits, latents

        # winner-takes-all candidate selection (Forward XM)

        candidate_losses = rearrange(cat(losses), '(b k) -> b k', b = batch, k = candidates)
        intermediates = None

        if needs_intermediates:
            intermediates = all_intermediates[0] if len(all_intermediates) == 1 else all_intermediates
            if not isinstance(intermediates, list):
                intermediates.logits = candidate_logits

        try:
            winner = winner_fn(candidate_losses, intermediates)
        except TypeError:
            winner = winner_fn(candidate_losses)

        if winner.ndim > 1:
            winner = winner.argmax(dim = -1)

        winner_loss = batched_index_select(candidate_losses, winner, dim = 1).mean()

        if not calc_repulsion:
            return winner_loss

        # diversity via Jensen-Shannon divergence across candidates

        log_prob = candidate_logits.log_softmax(dim = -1)
        log_mixture = (log_prob.logsumexp(dim = 1, keepdim = True) - math.log(candidates)).expand_as(log_prob)

        kl = F.kl_div(log_mixture, log_prob, log_target = True, reduction = 'none').sum(dim = -1)
        repulsive_kl = masked_mean(reduce(kl, 'b k n -> b n', 'mean'), mask = loss_mask)

        return winner_loss - repulsive_loss_weight * repulsive_kl
