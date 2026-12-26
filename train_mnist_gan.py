# /// script
# dependencies = [
#   "einops",
#   "fire",
#   "torchvision",
#   "tqdm",
#   "x-transformers",
# ]
# ///

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import fire
import tqdm

import torch
from torch import nn, Tensor
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets
from torchvision.utils import save_image

from einops import rearrange
from x_transformers import Encoder

# helpers

def pick_device(cpu: bool = False) -> torch.device:
    if cpu:
        return torch.device('cpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def zero_centered_gp(logits: Tensor, imgs: Tensor) -> Tensor:
    # contiguous grad_outputs avoids PyTorch MPS stride-0 Linear backward bug on logits.sum()
    grads = torch.autograd.grad(logits, imgs, torch.ones_like(logits), create_graph = True)[0]
    return 0.5 * grads.flatten(1).square().sum(dim = 1).mean()

@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, step: int, min_alpha: float = 0.005):
    alpha = max(min_alpha, 1.0 / (step + 1))
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p, alpha)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)

# models

class Generator(nn.Module):
    def __init__(self, z_dim: int = 64, ch: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, ch * 4 * 7 * 7, bias = False),
            nn.Unflatten(1, (ch * 4, 7, 7)),
            nn.BatchNorm2d(ch * 4),
            nn.SiLU(),
            nn.ConvTranspose2d(ch * 4, ch * 2, 4, stride = 2, padding = 1, bias = False),
            nn.BatchNorm2d(ch * 2),
            nn.SiLU(),
            nn.ConvTranspose2d(ch * 2, ch, 4, stride = 2, padding = 1, bias = False),
            nn.BatchNorm2d(ch),
            nn.SiLU(),
            nn.Conv2d(ch, 1, 3, padding = 1),
            nn.Tanh()
        )

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z)

class AttentionDiscriminator(nn.Module):
    def __init__(self, dim: int = 128, depth: int = 2, heads: int = 4, attn_flash: bool = True):
        super().__init__()
        self.to_tokens = nn.Sequential(
            nn.Conv2d(1, dim // 2, 5, stride = 2, padding = 2),
            nn.LeakyReLU(0.2, inplace = True),
            nn.Conv2d(dim // 2, dim, 3, stride = 2, padding = 1),
            nn.LeakyReLU(0.2, inplace = True)
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 49, dim) * 0.02)
        self.enc = Encoder(
            dim = dim,
            depth = depth,
            heads = heads,
            rotary_pos_emb = True,
            attn_flash = attn_flash
        )
        self.to_logit = nn.Linear(dim, 1)

    def forward(self, img: Tensor) -> Tensor:
        tokens = rearrange(self.to_tokens(img), 'b d h w -> b (h w) d') + self.pos_emb
        return self.to_logit(self.enc(tokens).mean(dim = 1)).squeeze(-1)

# training (R3GAN: relativistic pairing loss + R1 & R2 double-backward gradient penalties)

def train(
    num_steps: int = 3500,
    batch_size: int = 128,
    learning_rate: float = 3e-4,
    min_lr: float = 5e-5,
    gamma: float = 0.5,
    z_dim: int = 64,
    dim: int = 128,
    depth: int = 2,
    heads: int = 4,
    attn_flash: bool = True,
    sample_every: int = 500,
    log_every: int = 100,
    data_dir: str = './data',
    results_dir: str = './results_mnist_gan',
    cpu: bool = False,
    seed: int = 42,
):
    torch.manual_seed(seed)
    device = pick_device(cpu)

    out_dir = Path(results_dir)
    out_dir.mkdir(parents = True, exist_ok = True)

    # load MNIST directly into device memory (60k x 28 x 28 ~ 188 MB)

    ds = datasets.MNIST(data_dir, train = True, download = True)
    real_imgs = (ds.data.float().unsqueeze(1).to(device) / 127.5) - 1.0
    num_imgs = real_imgs.shape[0]

    gen = Generator(z_dim = z_dim, ch = dim).to(device)
    gen_ema = deepcopy(gen)
    disc = AttentionDiscriminator(dim = dim, depth = depth, heads = heads, attn_flash = attn_flash).to(device)

    opt_g = Adam(gen.parameters(), lr = learning_rate, betas = (0.0, 0.9))
    opt_d = Adam(disc.parameters(), lr = learning_rate, betas = (0.0, 0.9))
    sched_g = CosineAnnealingLR(opt_g, T_max = num_steps, eta_min = min_lr)
    sched_d = CosineAnnealingLR(opt_d, T_max = num_steps, eta_min = min_lr)

    fixed_z = torch.randn(64, z_dim, device = device)
    pbar = tqdm.tqdm(range(1, num_steps + 1), desc = f'mnist-r3gan ({device.type})')

    for step in pbar:
        idx = torch.randint(0, num_imgs, (batch_size,), device = device)
        real = real_imgs[idx].detach().requires_grad_(True)

        with torch.no_grad():
            fake_d = gen(torch.randn(batch_size, z_dim, device = device))
        fake_d = fake_d.detach().requires_grad_(True)

        # discriminator step (double backward through fused attention via R1 + R2)

        d_real = disc(real)
        d_fake = disc(fake_d)
        r1 = zero_centered_gp(d_real, real)
        r2 = zero_centered_gp(d_fake, fake_d)

        d_loss = F.softplus(-(d_real - d_fake)).mean() + gamma * (r1 + r2)
        opt_d.zero_grad()
        d_loss.backward()
        opt_d.step()

        # generator step (relativistic pairing)

        fake_g = gen(torch.randn(batch_size, z_dim, device = device))
        with torch.no_grad():
            d_real_ref = disc(real)
        g_loss = F.softplus(-(disc(fake_g) - d_real_ref)).mean()

        opt_g.zero_grad()
        g_loss.backward()
        opt_g.step()

        sched_g.step()
        sched_d.step()
        update_ema(gen_ema, gen, step)

        if step == 1 or step % log_every == 0:
            pbar.set_postfix(
                d_gap = f'{(d_real - d_fake).mean().item():+.2f}',
                r1 = f'{r1.item():.3f}',
                r2 = f'{r2.item():.3f}'
            )

        if step % sample_every == 0 or step == num_steps:
            gen_ema.eval()
            with torch.no_grad():
                samples = ((gen_ema(fixed_z) + 1.0) * 0.5).clamp(0.0, 1.0)
            save_image(samples, out_dir / f'step_{step:05d}.png', nrow = 8, padding = 2)
            gen_ema.train()

if __name__ == '__main__':
    fire.Fire(train)
