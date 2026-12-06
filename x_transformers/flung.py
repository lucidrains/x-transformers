# FLUNG - towards training your language flow model from scratch
# Abdessaied et al. (Black Forest Labs) - https://arxiv.org/abs/2612.06003

from __future__ import annotations

import math
from random import random
from typing import NamedTuple

import torch
from torch import nn, cat, arange, Tensor
from torch.nn import Module, RMSNorm
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, BlockMask

import einx
from einops import rearrange, repeat
from torch_einops_utils import (
    cross_entropy,
    exclusive_cumsum,
    lens_to_mask,
    masked_mean,
    pad_left_at_dim,
    pad_right_at_dim,
    temp_eval
)
from torch_einops_utils.shape import shape, size

from x_transformers.x_transformers import Encoder
from x_transformers.autoregressive_wrapper import top_p

# helpers

def exists(val):
    return val is not None

def default(val, fallback):
    return val if exists(val) else fallback

def divisible_by(num, den):
    return (num % den) == 0

def is_batch_tensor(t, batch):
    return torch.is_tensor(t) and t.ndim > 0 and t.shape[0] == batch

def get_seq_positions(seq_len: int, device: torch.device, mask: Tensor | None = None) -> Tensor:
    return exclusive_cumsum(mask.long(), dim = -1) if exists(mask) else arange(seq_len, device = device)

class FlowSchedule(NamedTuple):
    times: Tensor
    block_ids: Tensor | None
    use_self_cond: bool

def l2norm(tensor):
    dtype = tensor.dtype
    return F.normalize(tensor.float(), dim = -1).to(dtype)

def resolve_mask(
    mask: Tensor | None,
    lens: Tensor | None,
    batch: int,
    seq_len: int,
    device: torch.device
) -> Tensor | None:
    assert not (exists(mask) and exists(lens)), 'cannot pass both mask and lens'

    if exists(lens):
        shape(lens, 'b', b = batch)
        mask = lens_to_mask(lens.to(device), max_len = seq_len)

    if not exists(mask):
        return None

    shape(mask, 'b n', b = batch, n = seq_len)
    return mask.to(device = device, dtype = torch.bool)

# attention masks

def semi_ar_mask(
    block_ids: Tensor,
    mask: Tensor | None = None,
    use_flex = False
) -> Tensor | BlockMask:
    # block-causal over [clean, noisy]

    batch, seq_len = shape(block_ids, 'b n')
    device = block_ids.device

    if exists(mask):
        shape(mask, 'b n', b = batch, n = seq_len)
        mask = mask.to(device = device, dtype = torch.bool)

    if not use_flex:
        clean_to_clean = einx.greater_equal('b i, b j -> b 1 i j', block_ids, block_ids)
        clean_to_noisy = torch.zeros_like(clean_to_clean)
        noisy_to_clean = einx.greater('b i, b j -> b 1 i j', block_ids, block_ids)
        noisy_to_noisy = einx.equal('b i, b j -> b 1 i j', block_ids, block_ids)

        clean_row = cat((clean_to_clean, clean_to_noisy), dim = -1)
        noisy_row = cat((noisy_to_clean, noisy_to_noisy), dim = -1)
        attn_mask = cat((clean_row, noisy_row), dim = -2)

        if exists(mask):
            valid = repeat(mask, 'b n -> b (two n)', two = 2)
            attn_mask = attn_mask & einx.logical_and('b i, b j -> b 1 i j', valid, valid)

        return attn_mask

    def mask_mod(b, h, q, k):
        q_pos, k_pos = q % seq_len, k % seq_len
        q_is_noisy, k_is_noisy = q >= seq_len, k >= seq_len
        q_block, k_block = block_ids[b, q_pos], block_ids[b, k_pos]

        clean_to_clean = (~q_is_noisy) & (~k_is_noisy) & (q_block >= k_block)
        noisy_to_clean = q_is_noisy & (~k_is_noisy) & (q_block > k_block)
        noisy_to_noisy = q_is_noisy & k_is_noisy & (q_block == k_block)
        allowed = clean_to_clean | noisy_to_clean | noisy_to_noisy

        if exists(mask):
            allowed = allowed & mask[b, q_pos] & mask[b, k_pos]

        return allowed

    return create_block_mask(mask_mod, batch, None, seq_len * 2, seq_len * 2, device = device)

def block_causal_mask(
    block_ids: Tensor,
    mask: Tensor | None = None,
    use_flex = False
) -> Tensor | BlockMask:
    # block-causal mask for block-wise sampling

    assert block_ids.ndim in (1, 2)
    device, seq_len = block_ids.device, block_ids.shape[-1]
    batch = block_ids.shape[0] if block_ids.ndim == 2 else (mask.shape[0] if exists(mask) else None)

    if exists(mask):
        shape(mask, 'b n', b = batch, n = seq_len)
        mask = mask.to(device = device, dtype = torch.bool)

    if not use_flex:
        pattern = 'i, j -> 1 1 i j' if block_ids.ndim == 1 else 'b i, b j -> b 1 i j'
        attn_mask = einx.greater_equal(pattern, block_ids, block_ids)

        if exists(mask):
            attn_mask = attn_mask & einx.logical_and('b i, b j -> b 1 i j', mask, mask)

        return attn_mask

    def mask_mod(b, h, q, k):
        q_block = block_ids[q] if block_ids.ndim == 1 else block_ids[b, q]
        k_block = block_ids[k] if block_ids.ndim == 1 else block_ids[b, k]
        allowed = q_block >= k_block

        if exists(mask):
            allowed = allowed & mask[b, q] & mask[b, k]

        return allowed

    return create_block_mask(mask_mod, batch, None, seq_len, seq_len, device = device)

# time conditioning

class SinusoidalPosEmb(Module):
    def __init__(self, dim: int, theta = 10000., scale = 1000.):
        super().__init__()
        assert divisible_by(dim, 2)
        half_dim = dim // 2
        freq_seq = arange(half_dim).float() / max(half_dim - 1, 1)
        self.register_buffer('freqs', theta ** -freq_seq, persistent = False)
        self.scale = scale

    def forward(self, times: Tensor) -> Tensor:
        dtype = self.freqs.dtype
        angles = einx.multiply('..., d -> ... d', times.float() * self.scale, self.freqs.float())
        return cat((angles.sin(), angles.cos()), dim = -1).to(dtype)

# main class

class Flung(Module):
    """FLUNG - variational flow matching language model. t = 0 noise, t = 1 data."""

    def __init__(
        self,
        *,
        num_tokens: int,
        attn_layers: Encoder,
        embed_scale = 1.2,
        norm_pred_embed = False, # project predicted clean embedding back onto radius-c sphere
        block_size: int | None = 32, # None for single block (no block causal)
        tie_embedding = False,
        self_condition = True,
        self_condition_prob = 0.5,
        logit_offset = -1.0,
        logit_std = 0.4,
        tail_prob = 0.05,
        tail_bounds = (0.45, 0.8),
        use_flex_attn: bool | None = None
    ):
        super().__init__()
        low_bound, high_bound = tail_bounds
        assert not attn_layers.causal, 'attn_layers must be bidirectional (use Encoder)'
        assert attn_layers.need_condition, 'attn_layers must enable time conditioning (e.g. use_adaptive_rmsnorm = True)'
        assert num_tokens >= 2 and embed_scale > 0. and 0. <= tail_prob <= 0.5
        assert 0. <= low_bound <= high_bound <= 1.
        assert not exists(block_size) or block_size >= 1

        dim = attn_layers.dim
        time_dim = attn_layers.dim_condition

        self.dim = dim
        self.num_tokens = num_tokens
        self.embed_scale = embed_scale
        self.norm_pred_embed = norm_pred_embed
        self.block_size = block_size
        self.use_flex_attn = use_flex_attn

        self.self_condition = self_condition
        self.self_condition_prob = self_condition_prob
        self.self_cond_scale = math.sqrt(dim) / embed_scale

        # fixed-radius normalized embeddings on the sphere (Eq. 9)

        self.embed_weight = nn.Parameter(l2norm(torch.randn(num_tokens, dim)))

        # decodability boundary t* and aligned noise schedule (Eq. 10-11)

        two_ln_vocab = 2. * math.log(num_tokens)
        assert two_ln_vocab < dim, f'dim ({dim}) must exceed 2 * ln(num_tokens) ({two_ln_vocab:.2f})'

        critical_snr = math.sqrt(two_ln_vocab / (1. - two_ln_vocab / dim))
        t_star = 1. / (1. + embed_scale / critical_snr)

        self.t_star = t_star
        self.logit_mean = math.log(t_star / (1. - t_star)) + logit_offset
        self.logit_std = logit_std
        self.tail_prob = tail_prob
        self.tail_bounds = tail_bounds

        # denoiser

        dim_in = dim
        if self_condition:
            dim_in = dim * 2

        self.in_norm = RMSNorm(dim)
        self.to_model_dim = nn.Linear(dim_in, dim)

        self.time_cond_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

        self.attn_layers = attn_layers
        self.final_norm = RMSNorm(dim)

        self.to_logits = None
        if not tie_embedding:
            self.to_logits = nn.Linear(dim, num_tokens, bias = False)

    @property
    def device(self) -> torch.device:
        return self.embed_weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.embed_weight.dtype

    @property
    def use_flex(self) -> bool:
        return default(self.use_flex_attn, self.device.type in ('cuda', 'xpu'))

    @property
    def embed_table(self) -> Tensor:
        return l2norm(self.embed_weight) * self.embed_scale

    def expected_embed(
        self,
        logits: Tensor,
        embed_table: Tensor | None = None,
        temperature = 1.0,
        filter_logits_fn = None,
        filter_kwargs: dict | None = None,
        norm_pred_embed: bool | None = None
    ) -> Tensor:
        # Eq. 7 - expected clean embedding, optionally projected back onto radius-c sphere

        embed_table = default(embed_table, self.embed_table)
        norm_pred_embed = default(norm_pred_embed, self.norm_pred_embed)

        if temperature <= 0.:
            return F.embedding(logits.argmax(dim = -1), embed_table)

        logits = logits.float() / temperature

        if exists(filter_logits_fn):
            logits = filter_logits_fn(logits, **default(filter_kwargs, dict()))

        probs = logits.softmax(dim = -1).to(embed_table.dtype)
        pred_embed = einx.dot('... v, v d -> ... d', probs, embed_table)

        if norm_pred_embed:
            pred_embed = l2norm(pred_embed) * self.embed_scale

        return pred_embed

    def sample_times(self, *dims: int) -> Tensor:
        # Eq. 11 - logit-normal body around t*, with uniform tails

        device = self.device
        low_bound, high_bound = self.tail_bounds
        mixture_draw, tail_draw = torch.rand(2, *dims, device = device)

        body = torch.normal(self.logit_mean, self.logit_std, size = dims, device = device).sigmoid()
        low_tail = tail_draw * low_bound
        high_tail = high_bound + tail_draw * (1. - high_bound)

        times = torch.where(mixture_draw < self.tail_prob, low_tail, body)
        times = torch.where(mixture_draw >= (1. - self.tail_prob), high_tail, times)
        return times.clamp(min = 0., max = 1. - 1e-5)

    def denoise(
        self,
        noisy_embed: Tensor,
        noisy_times: Tensor,
        clean_embed: Tensor | None = None,
        self_cond: Tensor | None = None,
        mask: Tensor | None = None,
        pos: Tensor | None = None,
        attn_mask: Tensor | BlockMask | None = None
    ) -> Tensor:
        # [clean context, noisy] for sampling, [clean, noisy] for training

        prefix_len = 0
        hidden = noisy_embed

        if exists(clean_embed):
            prefix_len = size(clean_embed, 'b [n] d')
            hidden = cat((clean_embed, noisy_embed), dim = 1)

        times = pad_left_at_dim(noisy_times, prefix_len, dim = 1, value = 1.)
        hidden = self.in_norm(hidden)

        if self.self_condition:
            if not exists(self_cond):
                self_cond = torch.zeros_like(noisy_embed)

            self_cond = pad_left_at_dim(self_cond, prefix_len, dim = 1)
            hidden = cat((hidden, self_cond * self.self_cond_scale), dim = -1)

        hidden = self.to_model_dim(hidden)
        time_cond = self.time_cond_mlp(times)

        hidden = self.attn_layers(hidden, condition = time_cond, mask = mask, pos = pos, attn_mask = attn_mask)
        hidden = self.final_norm(hidden[:, prefix_len:])

        if exists(self.to_logits):
            return self.to_logits(hidden)

        # tied readout from normalized embeddings

        return F.linear(hidden, l2norm(self.embed_weight))

    @temp_eval
    @torch.no_grad()
    def sample(
        self,
        seq_len: int,
        batch_size = 1,
        prompt: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        prompt_lens: Tensor | None = None,
        steps = 64,
        sampler = 'sde',
        gamma = 5.0,
        temperature = 0.3,
        filter_logits_fn = top_p,
        filter_kwargs = dict(thres = 0.9),
        norm_pred_embed: bool | None = None
    ) -> Tensor:
        assert seq_len > 0 and steps >= 1 and sampler in ('sde', 'ode')
        assert exists(prompt) or (not exists(prompt_mask) and not exists(prompt_lens)), 'prompt must be passed if prompt_mask or prompt_lens is given'

        device, dtype = self.device, self.dtype
        embed_table = self.embed_table
        is_sde = sampler == 'sde'
        is_block_causal = exists(self.block_size)

        tokens = torch.empty((batch_size, 0), dtype = torch.long, device = device)

        if exists(prompt):
            tokens = prompt.to(device)
            if tokens.ndim == 1:
                tokens = rearrange(tokens, 'n -> 1 n')
                if exists(prompt_mask) and prompt_mask.ndim == 1:
                    prompt_mask = rearrange(prompt_mask, 'n -> 1 n')
                if exists(prompt_lens) and prompt_lens.ndim == 0:
                    prompt_lens = rearrange(prompt_lens, '-> 1')

        batch_size, prompt_len = shape(tokens, 'b n')
        token_mask = resolve_mask(prompt_mask, prompt_lens, batch_size, prompt_len, device)

        block_size = default(self.block_size, seq_len)
        num_blocks = math.ceil(seq_len / block_size)

        time_steps = torch.linspace(0., 1., steps + 1, device = device)
        time_pairs = list(zip(time_steps[:-1], time_steps[1:]))

        for _ in range(num_blocks):
            prefix_len = size(tokens, 'b [n]')
            clean_embed = denoise_mask = pos = attn_mask = None

            if prefix_len > 0:
                embed_tokens = tokens.masked_fill(~token_mask, 0) if exists(token_mask) else tokens
                clean_embed = F.embedding(embed_tokens, embed_table)

                full_mask = pad_right_at_dim(token_mask, block_size, value = True) if exists(token_mask) else None
                pos = exclusive_cumsum(full_mask.long(), dim = -1) if exists(full_mask) else None

                if is_block_causal:
                    seq_positions = pos if exists(pos) else arange(prefix_len + block_size, device = device)
                    block_offset = (-token_mask.sum(dim = -1, keepdim = True)) % block_size if exists(token_mask) else (-prefix_len) % block_size
                    block_ids = (seq_positions + block_offset) // block_size
                    attn_mask = block_causal_mask(block_ids, mask = full_mask, use_flex = self.use_flex)
                else:
                    denoise_mask = full_mask

            curr_embed = torch.randn(batch_size, block_size, self.dim, device = device, dtype = dtype)
            self_cond = None

            for curr_time, next_time in time_pairs:
                step_embed, step_time = curr_embed, curr_time

                # Eq. 14 - backtrack to a noisier point

                if is_sde and gamma > 0.:
                    keep = (1. - gamma * (next_time - curr_time)).clamp(0., 1.)
                    step_time = keep * curr_time

                    noise_var = (1. - step_time).square() - (keep * (1. - curr_time)).square()
                    noise_std = noise_var.clamp(min = 0.).sqrt()
                    noise = torch.randn_like(curr_embed)

                    step_embed = (keep * curr_embed.float() + noise_std * noise.float()).to(dtype)

                logits = self.denoise(
                    step_embed,
                    step_time.expand(batch_size, block_size),
                    clean_embed = clean_embed,
                    self_cond = self_cond,
                    mask = denoise_mask,
                    pos = pos,
                    attn_mask = attn_mask
                )

                if next_time >= 1.:
                    break

                # Eq. 7 - expected clean embedding

                pred_embed = self.expected_embed(
                    logits,
                    embed_table = embed_table,
                    temperature = temperature,
                    filter_logits_fn = filter_logits_fn,
                    filter_kwargs = filter_kwargs,
                    norm_pred_embed = norm_pred_embed
                )

                if self.self_condition:
                    self_cond = pred_embed

                # Eq. 8 (ODE) or Eq. 15 (SDE)

                source = curr_embed
                step_weight = (next_time - curr_time) / (1. - curr_time).clamp(min = 1e-5)

                if is_sde:
                    source = torch.randn_like(curr_embed)
                    step_weight = next_time

                curr_embed = source.float().lerp(pred_embed.float(), step_weight).to(dtype)

            tokens = cat((tokens, logits.argmax(dim = -1)), dim = 1)

            if exists(token_mask):
                token_mask = pad_right_at_dim(token_mask, block_size, value = True)

        return tokens.narrow(1, prompt_len, seq_len)

    def sample_schedule(
        self,
        tokens: Tensor,
        *,
        times: Tensor | None = None,
        mask: Tensor | None = None,
        lens: Tensor | None = None,
        block_ids: Tensor | None = None,
        use_self_cond: bool | None = None
    ) -> FlowSchedule:
        batch, seq_len = shape(tokens, 'b n')
        assert seq_len > 0
        device = tokens.device

        if exists(self.block_size) and not exists(block_ids):
            mask = resolve_mask(mask, lens, batch, seq_len, device)
            seq_positions = get_seq_positions(seq_len, device, mask)
            block_offset = torch.randint(0, self.block_size, (batch, 1), device = device)
            block_ids = (seq_positions + block_offset) // self.block_size

        if exists(block_ids):
            shape(block_ids, 'b n', b = batch, n = seq_len)
            block_ids = block_ids.to(device)

        if not exists(times):
            if exists(block_ids):
                assert exists(self.block_size)
                num_blocks = 1 + math.ceil((seq_len - 1) / self.block_size)
                block_times = self.sample_times(batch, num_blocks)
                times = einx.get_at('b [m], b n -> b n', block_times, block_ids)
            else:
                times = self.sample_times(batch)

        if times.ndim == 1:
            times = repeat(times, 'b -> b n', n = seq_len)

        shape(times, 'b n', b = batch, n = seq_len)
        times = times.to(device)

        if not exists(use_self_cond):
            use_self_cond = self.self_condition and self.training and random() < self.self_condition_prob

        return FlowSchedule(times, block_ids, use_self_cond)

    def forward(
        self,
        tokens: Tensor,
        noise: Tensor | None = None,
        times: Tensor | None = None,
        mask: Tensor | None = None,
        lens: Tensor | None = None,
        block_ids: Tensor | None = None,
        use_self_cond: bool | None = None,
        loss_reduction = 'mean'
    ) -> Tensor:
        assert loss_reduction in ('mean', 'none')
        batch, seq_len = shape(tokens, 'b n')
        assert seq_len > 0
        device, dtype = tokens.device, self.dtype

        mask = resolve_mask(mask, lens, batch, seq_len, device)

        embed_table = self.embed_table
        embed_tokens = tokens.masked_fill(~mask, 0) if exists(mask) else tokens
        clean_embed = F.embedding(embed_tokens, embed_table)

        if not exists(noise):
            noise = torch.randn_like(clean_embed)
        else:
            shape(noise, 'b n d', b = batch, n = seq_len, d = self.dim)
            noise = noise.to(device = device, dtype = dtype)

        times, block_ids, use_self_cond = self.sample_schedule(
            tokens, times = times, mask = mask, block_ids = block_ids, use_self_cond = use_self_cond
        )

        # semi-AR - [clean, noisy] copies share block ids

        clean_prefix = pos = attn_mask = None
        denoise_mask = mask

        if exists(block_ids):
            seq_positions = get_seq_positions(seq_len, device, mask)
            clean_prefix = clean_embed
            pos = repeat(seq_positions, '... n -> ... (two n)', two = 2)
            attn_mask = semi_ar_mask(block_ids, mask = mask, use_flex = self.use_flex)
            denoise_mask = None

        # linear flow path x_t = t * x_1 + (1 - t) * x_0 (Eq. 2)

        noisy_embed = (
            einx.multiply('b n, b n d -> b n d', times, clean_embed.float()) +
            einx.multiply('b n, b n d -> b n d', 1. - times, noise.float())
        ).to(dtype)

        # self-conditioning on first pass (Section 4)

        self_cond = None

        if self.self_condition and use_self_cond:
            with torch.no_grad():
                prev_logits = self.denoise(
                    noisy_embed,
                    times,
                    clean_embed = clean_prefix,
                    mask = denoise_mask,
                    pos = pos,
                    attn_mask = attn_mask
                )
                self_cond = self.expected_embed(prev_logits, embed_table = embed_table)

        logits = self.denoise(
            noisy_embed,
            times,
            clean_embed = clean_prefix,
            self_cond = self_cond,
            mask = denoise_mask,
            pos = pos,
            attn_mask = attn_mask
        )

        losses = cross_entropy(logits, embed_tokens, class_dim = -1, reduction = 'none')

        if loss_reduction == 'none':
            return masked_mean(losses, mask, dim = -1)

        return masked_mean(losses, mask)

# explorative modeling (forward xm)
# Alexi Gladstone et al. - https://arxiv.org/abs/2607.27372
# K-antithetic Gaussian noise - Jia et al. - https://arxiv.org/abs/2506.06185

class XMWrapper(Module):
    def __init__(
        self,
        model: Flung,
        candidates = 2,
        max_batch_size: int | None = None,
        antithetic_noise = True
    ):
        super().__init__()
        assert candidates >= 1
        self.model = model
        self.candidates = candidates
        self.max_batch_size = max_batch_size
        self.antithetic_noise = antithetic_noise

    def sample(self, *args, **kwargs) -> Tensor:
        return self.model.sample(*args, **kwargs)

    def forward(
        self,
        tokens: Tensor,
        *,
        candidates: int | None = None,
        max_batch_size: int | None = None,
        antithetic_noise: bool | None = None,
        **kwargs
    ) -> Tensor:
        candidates = default(candidates, self.candidates)
        max_batch_size = default(max_batch_size, self.max_batch_size)
        antithetic_noise = default(antithetic_noise, self.antithetic_noise)
        assert candidates >= 1

        if candidates == 1:
            return self.model(tokens, **kwargs)

        batch, seq_len = shape(tokens, 'b n')
        device, dtype = tokens.device, self.model.dtype

        # draw shared schedule once across all candidates

        noise = kwargs.pop('noise', None)
        kwargs = {**kwargs, **self.model.sample_schedule(tokens, **kwargs)._asdict()}

        # candidate noises (K-antithetic equicorrelated Gaussian when enabled)

        if not exists(noise):
            noise = torch.randn((batch, candidates, seq_len, self.model.dim), device = device)
            if antithetic_noise:
                noise = (noise - noise.mean(dim = 1, keepdim = True)) * math.sqrt(candidates / (candidates - 1))
            noise = noise.to(dtype)

        shape(noise, 'b k n d', b = batch, k = candidates, n = seq_len, d = self.model.dim)

        # expand batch inputs K times and evaluate in chunks

        total = batch * candidates
        chunk_size = default(max_batch_size, total)
        assert chunk_size >= 1

        tokens_k = repeat(tokens, 'b n -> (b k) n', k = candidates)
        kwargs_k = {k: repeat(v, 'b ... -> (b k) ...', k = candidates) if is_batch_tensor(v, batch) else v for k, v in kwargs.items()}
        kwargs_k['noise'] = rearrange(noise, 'b k n d -> (b k) n d')

        losses = []

        for start in range(0, total, chunk_size):
            chunk = slice(start, start + chunk_size)
            chunk_kwargs = {k: v[chunk] if is_batch_tensor(v, total) else v for k, v in kwargs_k.items()}
            losses.append(self.model(tokens_k[chunk], loss_reduction = 'none', **chunk_kwargs))

        candidate_losses = rearrange(cat(losses), '(b k) -> b k', b = batch, k = candidates)
        return candidate_losses.amin(dim = -1).mean()

# quick test

if __name__ == '__main__':
    flung = Flung(
        num_tokens = 256,
        block_size = 16,
        attn_layers = Encoder(
            dim = 128,
            depth = 2,
            heads = 4,
            rotary_pos_emb = True,
            use_adaptive_rmsnorm = True
        )
    )

    xm_flung = XMWrapper(flung, candidates = 2)

    tokens = torch.randint(0, 256, (2, 48))
    loss = xm_flung(tokens)
    loss.backward()

    prompt = torch.randint(0, 256, (2, 13))
    sampled = xm_flung.sample(seq_len = 32, prompt = prompt, steps = 8)
    shape(sampled, 'b n', b = 2, n = 32)
