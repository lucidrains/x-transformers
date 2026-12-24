# /// script
# dependencies = [
#   "accelerate",
#   "ema_pytorch",
#   "fire",
#   "tqdm",
#   "x-transformers"
# ]
# ///

from __future__ import annotations

import gzip
import math
import random
from collections import namedtuple, defaultdict

import fire
import numpy as np
from tqdm import tqdm

import torch
from torch.nn import Module
import torch.nn.functional as F
from torch import nn, Tensor, tensor, is_tensor, cat
from torch.utils.data import DataLoader, Dataset

from einops import rearrange, repeat
from ema_pytorch import EMA
from accelerate import Accelerator
from torch_einops_utils import clamp, temp_eval, trainable_parameters

from x_transformers import TransformerWrapper, Decoder, RMSNorm, FeedForward
from x_transformers.autoregressive_wrapper import AutoregressiveWrapper, top_p

# Self-Masked Representation Training for Autoregressive Transformers
# applying the principles of 'Self-Flow' from Chefer, Esser, Rombach et al. at Black Forest Labs
# https://bfl.ai/research/self-flow

# constants

LN2 = math.log(2.)

LossBreakdown = namedtuple('LossBreakdown', ['gen_loss', 'ssl_loss', 'ssl_loss_next'])

# helpers

def exists(v):
    return v is not None

def default(*args):
    for arg in args:
        if exists(arg):
            return arg
    return None

def divisible_by(num, den):
    return (num % den) == 0

def resolve_layer_idx(
    depth: int,
    layer: float | int,
    min_idx = 0,
    max_idx = None
) -> int:
    max_idx = default(max_idx, depth - 1)
    if isinstance(layer, float):
        assert 0. < layer <= 1.
        idx = clamp(round(layer * depth) - 1, min_idx, max_idx)
    else:
        idx = layer
    assert min_idx <= idx <= max_idx
    return idx

def resolve_exec_orders(
    base_order: tuple[int, ...],
    len_block: int,
    student_layer: float | int,
    teacher_layer: float | int,
    student_order: tuple[int, ...] | None = None,
    teacher_order: tuple[int, ...] | None = None
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    step = len_block if divisible_by(len(base_order), len_block) else 1
    depth = len(base_order) // step
    shared = not exists(student_order) and not exists(teacher_order)

    if shared:
        assert depth >= 2, 'model depth must be at least 2'

    s_idx = resolve_layer_idx(depth, student_layer, max_idx = depth - 2 if shared else depth - 1) if not exists(student_order) else None
    t_idx = resolve_layer_idx(depth, teacher_layer, min_idx = s_idx + 1 if shared else 0) if not exists(teacher_order) else None

    student_order = tuple(student_order) if exists(student_order) else base_order[:step * (s_idx + 1)]
    teacher_order = tuple(teacher_order) if exists(teacher_order) else base_order[:step * (t_idx + 1)]
    assert len(student_order) > 0 and len(teacher_order) > 0
    return student_order, teacher_order

def mask_logits(logits: Tensor, mask_id: int | None) -> Tensor:
    if not exists(mask_id):
        return logits

    logits = logits.clone()
    logits[..., mask_id] = -torch.finfo(logits.dtype).max
    return logits

def ar_cross_entropy(logits: Tensor, target: Tensor, mask_id: int | None = None) -> Tensor:
    logits = mask_logits(logits, mask_id)
    return F.cross_entropy(rearrange(logits, 'b n v -> b v n'), target)

def corrupt_tokens(inp: Tensor, mask: Tensor, mask_id: int | None):
    if exists(mask_id):
        corrupted = torch.where(mask, mask_id, inp) if mask.any() else inp
        return corrupted, None

    return inp, ~mask

def sample_dual_rate_masks(
    shape: tuple[int, int],
    max_mask_prob: float,
    mask_ratio: float,
    device: torch.device,
    teacher_clean = False
) -> tuple[Tensor, Tensor]:
    # Dual-Timestep Scheduling (Self-Flow Eq. 4 & 5) adapted to discrete AR masking
    # coupled via a shared uniform draw u so teacher_mask <= student_mask everywhere

    batch, seq_len = shape

    r1 = torch.rand((batch,), device = device) * max_mask_prob
    r2 = torch.rand((batch,), device = device) * max_mask_prob
    r_clean = torch.zeros_like(r1) if teacher_clean else torch.minimum(r1, r2)

    r1_seq = repeat(r1, 'b -> b n', n = seq_len)
    r2_seq = repeat(r2, 'b -> b n', n = seq_len)

    if mask_ratio > 0.:
        subset_mask = torch.rand(shape, device = device) < mask_ratio
        rho = torch.where(subset_mask, r2_seq, r1_seq)
    else:
        rho = r1_seq

    u = torch.rand(shape, device = device)

    student_mask = u < rho
    teacher_mask = u < repeat(r_clean, 'b -> b n', n = seq_len)

    # never mask the first token

    student_mask[:, 0] = False
    teacher_mask[:, 0] = False

    return student_mask, teacher_mask

def cosine_sim_loss(pred: Tensor, target: Tensor) -> Tensor:
    return 1. - F.cosine_similarity(pred, target, dim = -1).mean()

# ssl wrapper modules

class SelfPredictRepresentation(Module):
    # https://arxiv.org/abs/2007.05929 - Max Schwarzer et al.

    def __init__(
        self,
        dim,
        dim_action,
        expansion_factor = 4.,
        detach_actions = True
    ):
        super().__init__()
        hidden_dim = int(dim * expansion_factor)

        self.state_norm = RMSNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim + dim_action, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

        self.detach_actions = detach_actions

    def forward(self, states, actions):
        if self.detach_actions:
            actions = actions.detach()

        state_action = cat((self.state_norm(states), actions), dim = -1)
        return self.mlp(state_action)

class SelfDistilledTraining(Module):
    def __init__(
        self,
        net: TransformerWrapper,
        mask_id: int | None = None,
        mask_ratio = 0.25,
        max_mask_prob = 0.5,
        ema_beta = 0.99,
        ema_kwargs: dict = dict(),
        kl_loss_weight = 0.1,
        teacher_layers_execute_order: tuple[int, ...] | None = None
    ):
        super().__init__()
        self.student = AutoregressiveWrapper(net)
        self.mask_id = mask_id

        ema_kwargs = dict(
            beta = ema_beta,
            update_after_step = 0,
            update_every = 1,
            include_online_model = False,
            use_foreach = True
        ) | ema_kwargs

        self.teacher = EMA(net, **ema_kwargs)

        self.mask_ratio = mask_ratio
        self.max_mask_prob = max_mask_prob
        self.kl_loss_weight = kl_loss_weight
        self.has_ssl_loss = kl_loss_weight > 0.
        self.teacher_exec_order = tuple(teacher_layers_execute_order) if exists(teacher_layers_execute_order) else None

        self.register_buffer('zero', tensor(0.), persistent = False)

    def update_teacher(self):
        self.teacher.update()

    def forward(
        self,
        x,
        loss_weight_scale = 1.,
        use_ema = False,
        layers_execute_order: tuple[int, ...] | None = None,
        teacher_layers_execute_order: tuple[int, ...] | None = None,
        **kwargs
    ):
        inp, target = x[:, :-1], x[:, 1:]

        if not self.training:
            eval_net = self.teacher.ema_model if use_ema else self.student.net
            eval_exec_order = default(teacher_layers_execute_order, layers_execute_order) if use_ema else layers_execute_order
            loss = ar_cross_entropy(eval_net(inp, layers_execute_order = eval_exec_order, **kwargs), target, mask_id = self.mask_id)
            return loss, LossBreakdown(loss, self.zero, None)

        # clean generative pass (zero train-inference gap)

        student_loss = ar_cross_entropy(self.student.net(inp, layers_execute_order = layers_execute_order, **kwargs), target, mask_id = self.mask_id)

        eff_weight = self.kl_loss_weight * loss_weight_scale
        if not self.has_ssl_loss or eff_weight <= 0.:
            return student_loss, LossBreakdown(student_loss, self.zero, None)

        # dual-rate coupled masking

        student_mask, teacher_mask = sample_dual_rate_masks(inp.shape, self.max_mask_prob, self.mask_ratio, x.device)
        student_inp, student_kv_mask = corrupt_tokens(inp, student_mask, self.mask_id)
        teacher_inp, teacher_kv_mask = corrupt_tokens(inp, teacher_mask, self.mask_id)

        student_logits = self.student.net(student_inp, self_attn_kv_mask = student_kv_mask, layers_execute_order = layers_execute_order, **kwargs)

        teacher_exec_order = default(teacher_layers_execute_order, self.teacher_exec_order, layers_execute_order)

        with torch.no_grad(), temp_eval(self.teacher.ema_model):
            teacher_logits = self.teacher.ema_model(teacher_inp, self_attn_kv_mask = teacher_kv_mask, layers_execute_order = teacher_exec_order, **kwargs)

        # reverse KL divergence

        student_log_probs = mask_logits(student_logits, self.mask_id).log_softmax(dim = -1)
        teacher_log_probs = mask_logits(teacher_logits, self.mask_id).log_softmax(dim = -1)

        ssl_loss = F.kl_div(teacher_log_probs, student_log_probs, log_target = True, reduction = 'none').sum(dim = -1).mean()

        total_loss = student_loss + eff_weight * ssl_loss
        return total_loss, LossBreakdown(student_loss, ssl_loss, None)

class SelfMaskedRepTraining(Module):
    def __init__(
        self,
        net: TransformerWrapper,
        mask_id: int | None = None,
        mask_ratio = 0.25,
        max_mask_prob = 0.5,
        ema_beta = 0.99,
        ema_kwargs: dict = dict(),
        rep_loss_weight = 0.3,
        student_layer: float | int = 0.3,
        teacher_layer: float | int = 0.7,
        student_layers_execute_order: tuple[int, ...] | None = None,
        teacher_layers_execute_order: tuple[int, ...] | None = None,
        predict_next_teacher = False,
        predict_head_expansion = 4,
        loss_fn = cosine_sim_loss
    ):
        super().__init__()
        self.student = AutoregressiveWrapper(net)
        self.mask_id = mask_id

        ema_kwargs = dict(
            beta = ema_beta,
            update_after_step = 0,
            update_every = 1,
            include_online_model = False,
            use_foreach = True
        ) | ema_kwargs

        self.teacher = EMA(net, **ema_kwargs)

        assert 0. <= mask_ratio <= 1. and 0. <= max_mask_prob <= 1.

        self.mask_ratio = mask_ratio
        self.max_mask_prob = max_mask_prob
        self.rep_loss_weight = rep_loss_weight
        self.has_ssl_loss = rep_loss_weight > 0.

        self.len_block = net.attn_layers.len_default_block
        self.student_layer = student_layer
        self.teacher_layer = teacher_layer
        self.has_custom_teacher_exec = exists(teacher_layers_execute_order)

        # early-exit or custom layer execution plans (~0.3D student, ~0.7D or more-looped teacher)

        self.student_exec_order, self.teacher_exec_order = resolve_exec_orders(
            net.attn_layers.layers_execute_order,
            self.len_block,
            student_layer,
            teacher_layer,
            student_layers_execute_order,
            teacher_layers_execute_order
        )

        self.predict_next_teacher = predict_next_teacher
        self.loss_fn = loss_fn

        # prediction head for representation alignment

        dim = net.attn_layers.dim

        self.projector = nn.Sequential(
            RMSNorm(dim),
            FeedForward(dim, mult = predict_head_expansion)
        )

        if predict_next_teacher:
            self.next_projector = SelfPredictRepresentation(dim, dim_action = dim, expansion_factor = predict_head_expansion)

        self.register_buffer('zero', tensor(0.), persistent = False)

    def update_teacher(self):
        self.teacher.update()

    def forward(
        self,
        x,
        loss_weight_scale = 1.,
        use_ema = False,
        layers_execute_order: tuple[int, ...] | None = None,
        student_layers_execute_order: tuple[int, ...] | None = None,
        teacher_layers_execute_order: tuple[int, ...] | None = None,
        **kwargs
    ):
        inp, target = x[:, :-1], x[:, 1:]

        if not self.training:
            eval_net = self.teacher.ema_model if use_ema else self.student.net
            eval_exec_order = default(teacher_layers_execute_order, layers_execute_order) if use_ema else layers_execute_order
            loss = ar_cross_entropy(eval_net(inp, layers_execute_order = eval_exec_order, **kwargs), target, mask_id = self.mask_id)
            return loss, LossBreakdown(loss, self.zero, None)

        # clean AR generative pass (zero train-inference gap)

        student_loss = ar_cross_entropy(self.student.net(inp, layers_execute_order = layers_execute_order, **kwargs), target, mask_id = self.mask_id)

        eff_weight = self.rep_loss_weight * loss_weight_scale
        if not self.has_ssl_loss or eff_weight <= 0.:
            return student_loss, LossBreakdown(student_loss, self.zero, None)

        # dual-rate coupled masking

        student_mask, teacher_mask = sample_dual_rate_masks(
            inp.shape,
            max_mask_prob = self.max_mask_prob,
            mask_ratio = self.mask_ratio,
            device = x.device,
            teacher_clean = self.predict_next_teacher
        )

        student_inp, student_kv_mask = corrupt_tokens(inp, student_mask, self.mask_id)
        teacher_inp, teacher_kv_mask = corrupt_tokens(inp, teacher_mask, self.mask_id)

        # resolve student & teacher layer execution orders

        student_exec_order = default(student_layers_execute_order, None if exists(layers_execute_order) else self.student_exec_order)
        teacher_exec_order = default(teacher_layers_execute_order, self.teacher_exec_order if (self.has_custom_teacher_exec or not exists(layers_execute_order)) else None)

        if exists(layers_execute_order):
            student_exec_order, teacher_exec_order = resolve_exec_orders(tuple(layers_execute_order), self.len_block, self.student_layer, self.teacher_layer, student_exec_order, teacher_exec_order)

        # masked student pass

        _, student_cache = self.student.net(
            student_inp,
            return_embeddings_and_intermediates = True,
            self_attn_kv_mask = student_kv_mask,
            layers_execute_order = student_exec_order,
            **kwargs
        )

        student_rep = student_cache.layer_hiddens[-1]

        # cleaner EMA teacher pass (can execute more loops / different layer order)

        with torch.no_grad(), temp_eval(self.teacher.ema_model):
            _, teacher_cache = self.teacher.ema_model(
                x if self.predict_next_teacher else teacher_inp,
                return_embeddings_and_intermediates = True,
                self_attn_kv_mask = None if self.predict_next_teacher else teacher_kv_mask,
                layers_execute_order = teacher_exec_order
            )

            teacher_rep = teacher_cache.layer_hiddens[-1]

        # representation alignment loss

        student_pred = self.projector(student_rep)
        teacher_rep_curr = teacher_rep[:, :-1] if self.predict_next_teacher else teacher_rep

        ssl_loss = self.loss_fn(student_pred, teacher_rep_curr)
        ssl_loss_next = None

        if self.predict_next_teacher:
            next_token_embed = self.student.net.token_emb(target)
            student_pred_next = self.next_projector(student_rep, next_token_embed)

            ssl_loss_next = self.loss_fn(student_pred_next, teacher_rep[:, 1:])
            ssl_loss = 0.5 * (ssl_loss + ssl_loss_next)

        total_loss = student_loss + eff_weight * ssl_loss
        return total_loss, LossBreakdown(student_loss, ssl_loss, ssl_loss_next)

# data helpers

def cycle(loader):
    while True:
        for data in loader:
            yield data

def decode_tokens(tokens):
    return ''.join(chr(max(32, min(126, int(t)))) for t in tokens)

class TextSamplerDataset(Dataset):
    def __init__(self, data, seq_len):
        super().__init__()
        self.data = data
        self.seq_len = seq_len

    def __getitem__(self, index):
        rand_start = torch.randint(0, self.data.size(0) - self.seq_len - 1, (1,))
        return self.data[rand_start: rand_start + self.seq_len + 1].long()

    def __len__(self):
        return self.data.size(0) // self.seq_len

def make_val_windows(val_data: Tensor, seq_len: int, num_windows = 256) -> Tensor:
    starts = torch.linspace(0, val_data.numel() - seq_len - 1, steps = num_windows).long()
    offsets = torch.arange(seq_len + 1, dtype = torch.long)
    return val_data[starts[:, None] + offsets[None, :]].long()

@torch.no_grad()
def evaluate_val_bpc(ssl_wrapper: Module, val_windows: Tensor, device: torch.device, batch_size = 32):
    ssl_wrapper.eval()
    online_loss = ema_loss = 0.
    chunks = val_windows.split(batch_size)

    for chunk in chunks:
        chunk = chunk.to(device)
        online_loss += ssl_wrapper(chunk, use_ema = False)[0].item()
        ema_loss += ssl_wrapper(chunk, use_ema = True)[0].item()

    n = len(chunks)
    return (online_loss / n) / LN2, (ema_loss / n) / LN2

# training

def train(
    num_batches = 1000,
    batch_size = 16,
    gradient_accumulate_every = 4,
    learning_rate = 1.5e-3,
    weight_decay = 1e-2,
    validate_every = 200,
    generate_every = 500,
    generate_length = 256,
    seq_len = 256,
    dim = 384,
    depth = 8,
    heads = 6,
    weight_tie_layers = False,
    layers_execute_order = None,
    student_layers_execute_order = None,
    teacher_layers_execute_order = None,
    attn_flash = True,
    mask_ratio = 0.25,
    max_mask_prob = 0.5,
    ema_beta = 0.99,
    rep_loss_weight = 0.3,
    cosine_decay_rep_weight = True,
    student_layer = 0.3,
    teacher_layer = 0.7,
    predict_next_teacher = False,
    predict_head_expansion = 4,
    use_ssl = True,
    use_mask_token = True,
    distill_type = 'cosine',
    mixed_precision = None,
    seed = 42
):
    torch.manual_seed(seed)
    random.seed(seed)

    # accelerator

    if not exists(mixed_precision):
        mixed_precision = 'bf16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'no'

    accelerator = Accelerator(mixed_precision = mixed_precision)
    device = accelerator.device

    if not use_ssl:
        rep_loss_weight = 0.

    # model (reserve token 256 as [MASK] when use_mask_token is enabled)

    num_tokens = 256
    mask_id = num_tokens if use_mask_token else None

    student = TransformerWrapper(
        num_tokens = num_tokens + (1 if exists(mask_id) else 0),
        max_seq_len = seq_len + 1,
        use_abs_pos_emb = False,
        attn_layers = Decoder(
            dim = dim,
            depth = depth,
            heads = heads,
            weight_tie_layers = weight_tie_layers,
            layers_execute_order = tuple(layers_execute_order) if exists(layers_execute_order) else None,
            rotary_pos_emb = True,
            attn_flash = attn_flash
        )
    )

    # ssl wrapper

    assert distill_type in ('cosine', 'reverse_kl'), f'unknown distill type {distill_type}'

    if distill_type == 'cosine':
        ssl_wrapper = SelfMaskedRepTraining(
            student,
            mask_id = mask_id,
            mask_ratio = mask_ratio,
            max_mask_prob = max_mask_prob,
            ema_beta = ema_beta,
            rep_loss_weight = rep_loss_weight,
            student_layer = student_layer,
            teacher_layer = teacher_layer,
            student_layers_execute_order = student_layers_execute_order,
            teacher_layers_execute_order = teacher_layers_execute_order,
            predict_next_teacher = predict_next_teacher,
            predict_head_expansion = predict_head_expansion
        )
    else:
        ssl_wrapper = SelfDistilledTraining(
            student,
            mask_id = mask_id,
            mask_ratio = mask_ratio,
            max_mask_prob = max_mask_prob,
            ema_beta = ema_beta,
            kl_loss_weight = rep_loss_weight,
            teacher_layers_execute_order = teacher_layers_execute_order
        )

    # enwik8 data

    with gzip.open('./data/enwik8.gz') as file:
        data = np.frombuffer(file.read(int(95e6)), dtype = np.uint8).copy()
        train_x, valid_x = np.split(data, [int(90e6)])
        data_train, data_val = torch.from_numpy(train_x), torch.from_numpy(valid_x)

    train_dataset = TextSamplerDataset(data_train, seq_len)
    val_dataset = TextSamplerDataset(data_val, seq_len)
    val_windows = make_val_windows(data_val, seq_len)

    train_loader = DataLoader(train_dataset, batch_size = batch_size, drop_last = True)

    # optimizer & schedule

    params = list(trainable_parameters(ssl_wrapper))
    optim = torch.optim.AdamW(params, lr = learning_rate, weight_decay = weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max = num_batches, eta_min = 5e-5)

    ssl_wrapper, train_loader, optim, scheduler = accelerator.prepare(ssl_wrapper, train_loader, optim, scheduler)
    train_loader = cycle(train_loader)

    # training loop

    for i in tqdm(range(num_batches), mininterval = 10., desc = 'training'):
        step = i + 1
        frac = i / max(1, num_batches - 1)
        weight_scale = 0.5 * (1. + math.cos(math.pi * frac)) if cosine_decay_rep_weight else 1.

        ssl_wrapper.train()

        total_loss = 0.
        total_breakdown = defaultdict(float)

        for _ in range(gradient_accumulate_every):
            seq = next(train_loader)

            loss, breakdown = ssl_wrapper(seq, loss_weight_scale = weight_scale)

            for k, v in breakdown._asdict().items():
                if exists(v) and is_tensor(v):
                    total_breakdown[k] += v.item() / gradient_accumulate_every

            loss = loss / gradient_accumulate_every
            accelerator.backward(loss)
            total_loss += loss.item()

        breakdown_str = ' | '.join(f'{k}: {v:.3f}' for k, v in total_breakdown.items())
        accelerator.print(f'{i}: loss: {total_loss:.3f} | {breakdown_str}')

        accelerator.clip_grad_norm_(params, 1.0)
        optim.step()
        scheduler.step()
        optim.zero_grad()

        accelerator.unwrap_model(ssl_wrapper).update_teacher()

        # validation

        if divisible_by(step, validate_every) or step == num_batches:
            val_bpc_onl, val_bpc_ema = evaluate_val_bpc(
                accelerator.unwrap_model(ssl_wrapper),
                val_windows,
                device = device,
                batch_size = max(32, batch_size)
            )
            accelerator.print(f'step {step} | val bpc (online): {val_bpc_onl:.4f} | val bpc (ema): {val_bpc_ema:.4f}')

        # generation

        if divisible_by(step, generate_every) and accelerator.is_main_process:
            unwrapped = accelerator.unwrap_model(ssl_wrapper)
            unwrapped.eval()

            inp = random.choice(val_dataset)[:-1]
            accelerator.print(f'\n{decode_tokens(inp.cpu().numpy())} \n\n {"*" * 100}')

            gen_wrapper = AutoregressiveWrapper(unwrapped.teacher.ema_model)

            sample = gen_wrapper.generate(
                prompts = inp.unsqueeze(0).to(device),
                seq_len = generate_length,
                cache_kv = True,
                filter_logits_fn = lambda logits, thres = 0.9: top_p(mask_logits(logits, mask_id), thres = thres)
            )

            accelerator.print(f'{decode_tokens(sample[0].cpu().numpy())}\n')

if __name__ == '__main__':
    fire.Fire(train)
