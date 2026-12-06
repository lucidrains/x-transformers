# /// script
# dependencies = [
#   "accelerate",
#   "ema-pytorch",
#   "fire",
#   "numpy",
#   "tqdm",
#   "x-transformers",
# ]
# ///

from __future__ import annotations

import gzip
import random

import fire
import tqdm
import numpy as np

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from accelerate import Accelerator
from ema_pytorch import EMA

from x_transformers import Encoder, Flung
from x_transformers.flung import XMWrapper

# helpers

def divisible_by(num, den):
    return (num % den) == 0

def cycle(loader):
    while True:
        for data in loader:
            yield data

def decode_tokens(tokens):
    return ''.join(chr(max(32, int(token))) for token in tokens)

# dataset

class TextSamplerDataset(Dataset):
    def __init__(self, data, seq_len):
        super().__init__()
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) // self.seq_len

    def __getitem__(self, index):
        start = torch.randint(0, len(self.data) - self.seq_len, (1,)).item()
        return self.data[start : start + self.seq_len].long()

# training

def train(
    num_batches = 100_000,
    batch_size = 4,
    grad_accum_every = 4,
    learning_rate = 3e-4,
    validate_every = 100,
    generate_every = 500,
    seq_len = 256,
    block_size = 32,
    prime_length = 48,
    generate_length = 128,
    dim = 512,
    depth = 6,
    heads = 8,
    sample_steps = 64,
    norm_pred_embed = False,
    xm_candidates = 1,
    cpu = False,
    data_path = './data/enwik8.gz'
):
    accelerator = Accelerator(cpu = cpu)
    device = accelerator.device

    # enwik8 data

    with gzip.open(data_path) as file:
        data = np.frombuffer(file.read(int(95e6)), dtype = np.uint8).copy()
        data_train, data_val = map(torch.from_numpy, np.split(data, [int(90e6)]))

    train_dataset = TextSamplerDataset(data_train, seq_len)
    val_dataset = TextSamplerDataset(data_val, seq_len)

    train_loader = DataLoader(train_dataset, batch_size = batch_size, drop_last = True)
    val_loader = DataLoader(val_dataset, batch_size = batch_size, drop_last = True)

    # model & optimizer

    model = Flung(
        num_tokens = 256,
        block_size = block_size,
        norm_pred_embed = norm_pred_embed,
        attn_layers = Encoder(
            dim = dim,
            depth = depth,
            heads = heads,
            rotary_pos_emb = True,
            use_adaptive_rmsnorm = True,
            use_adaptive_layerscale = True,
            dim_condition = dim * 4,
            ff_glu = True,
            attn_flash = True
        )
    )

    if xm_candidates > 1:
        model = XMWrapper(model, candidates = xm_candidates)

    optim = AdamW(model.parameters(), lr = learning_rate, betas = (0.9, 0.95), weight_decay = 0.1)

    model, optim, train_loader, val_loader = accelerator.prepare(
        model, optim, train_loader, val_loader
    )

    ema = EMA(accelerator.unwrap_model(model), beta = 0.999, update_every = 1, update_after_step = 100).to(device)
    train_loader, val_loader = cycle(train_loader), cycle(val_loader)

    # training loop

    pbar = tqdm.tqdm(range(1, num_batches + 1), mininterval = 2., desc = 'flung', disable = not accelerator.is_main_process)

    for step in pbar:
        model.train()
        total_loss = 0.

        for _ in range(grad_accum_every):
            loss = model(next(train_loader))
            accelerator.backward(loss / grad_accum_every)
            total_loss += loss.item()

        accelerator.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        optim.zero_grad()

        if accelerator.is_main_process:
            ema.update()

        pbar.set_postfix(loss = f'{total_loss / grad_accum_every:.3f}')

        if divisible_by(step, validate_every):
            model.eval()
            val_kwargs = dict(candidates = 1) if xm_candidates > 1 else dict()
            with torch.no_grad():
                val_loss = sum(model(next(val_loader), **val_kwargs).item() for _ in range(8)) / 8
            accelerator.print(f'\n[step {step}] val_loss: {val_loss:.4f}')

        if (divisible_by(step, generate_every) or step == num_batches) and accelerator.is_main_process:
            prompt = random.choice(val_dataset)[:prime_length].to(device)
            sampled = ema.ema_model.sample(seq_len = generate_length, prompt = prompt, steps = sample_steps)

            separator = '-' * 80
            accelerator.print(f'\n{separator}\n[prompt] {decode_tokens(prompt)}\n{separator}\n[sample] {decode_tokens(sampled[0])}\n{separator}\n')

if __name__ == '__main__':
    fire.Fire(train)
