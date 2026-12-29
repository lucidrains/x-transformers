# /// script
# dependencies = [
#   "einops",
#   "einx",
#   "fire",
#   "torch",
#   "torch-einops-utils",
#   "x-transformers",
# ]
# ///

from __future__ import annotations

import fire
import random
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Module, ModuleList
import einx
from einops import rearrange
from torch_einops_utils.shape import exists, shape, size

from x_transformers import (
    Attention,
    FeedForward,
    RMSNorm,
    default_device,
    joint_attention,
    joint_feedforward,
)

# minimal Mixture-of-Transformers (MoT) / MMDiT training demo using joint_attention + joint_feedforward
#
# references:
# - MMDiT (Esser, Rombach et al., 2024): "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis"
#   https://arxiv.org/abs/2403.03206
# - MoT (Liang et al., 2024): "Mixture-of-Transformers: A Sparse and Scalable Architecture for Multi-Modal Foundation Models"
#   https://arxiv.org/abs/2411.04996
#
# task: multimodal 2D grid visual QA + directional shift (Transfusion / MoT)
# sequence: [prompt_text (1D causal, len 2), image_grid (2D non-causal, HxW), answer_text (1D causal, len 2)]
# - prompt:  [BOS, DIR] where DIR in {UP, DOWN, LEFT, RIGHT}
# - image:   HxW grid of K colors with 1 unique ANCHOR cell at random interior (y, x)
#            image head predicts for every cell (y, x) the color of its neighbor at (y + dy, x + dx) (or BORDER)
# - answer:  [color(anchor + DIR), color(anchor - DIR)] predicted autoregressively by the text head
#
# trains on small grids height, width in {4..8}, then evaluates zero-shot OOD on unseen non-square 10x12 grids
# (where 1D raster stride changes from <=8 to 12, testing true 2D intra-lane + collapsed inter-lane RoPE / PoPE)

NUM_COLORS = 8
ANCHOR_ID  = NUM_COLORS          # 8
BORDER_ID  = NUM_COLORS + 1      # 9
IMG_VOCAB  = NUM_COLORS + 2      # 10

BOS_ID     = NUM_COLORS          # 8
DIR_OFFSET = NUM_COLORS + 1      # 9..12 -> UP, DOWN, LEFT, RIGHT
TEXT_VOCAB = NUM_COLORS + 5      # 13

DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))

# data generator

@torch.no_grad()
def sample_batch(batch_size: int, height: int, width: int, device: torch.device):
    grid = torch.randint(0, NUM_COLORS, (batch_size, height, width), device = device)
    anchor_y = torch.randint(1, height - 1, (batch_size,), device = device)
    anchor_x = torch.randint(1, width - 1, (batch_size,), device = device)
    batch_indices = torch.arange(batch_size, device = device)
    grid[batch_indices, anchor_y, anchor_x] = ANCHOR_ID

    dir_idx = torch.randint(0, 4, (batch_size,), device = device)
    delta_y = torch.tensor([delta[0] for delta in DIRECTIONS], device = device)[dir_idx]
    delta_x = torch.tensor([delta[1] for delta in DIRECTIONS], device = device)[dir_idx]

    # text prompt: [BOS, DIR]; text answer: [color(anchor + dir), color(anchor - dir)]

    prompt = torch.stack((torch.full_like(dir_idx, BOS_ID), dir_idx + DIR_OFFSET), dim = -1)
    forward_answer = grid[batch_indices, anchor_y + delta_y, anchor_x + delta_x]
    backward_answer = grid[batch_indices, anchor_y - delta_y, anchor_x - delta_x]
    answer = torch.stack((forward_answer, backward_answer), dim = -1)

    # image target: for every (y, x), color at (y + dy, x + dx) or BORDER_ID if out of bounds

    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device = device),
        torch.arange(width, device = device),
        indexing = 'ij',
    )
    neighbor_y = einx.add('h w, b -> b h w', grid_y, delta_y)
    neighbor_x = einx.add('h w, b -> b h w', grid_x, delta_x)
    in_bounds = (neighbor_y >= 0) & (neighbor_y < height) & (neighbor_x >= 0) & (neighbor_x < width)
    img_target = grid[rearrange(batch_indices, 'b -> b 1 1'), neighbor_y.clamp(0, height - 1), neighbor_x.clamp(0, width - 1)].masked_fill(~in_bounds, BORDER_ID)

    img_tokens = rearrange(grid, 'b h w -> b (h w)')
    img_target = rearrange(img_target, 'b h w -> b (h w)')
    return prompt, img_tokens, answer, img_target

# model: Mixture-of-Transformers composed from joint_attention + joint_feedforward

class JointMoT(Module):
    def __init__(self, dim = 128, depth = 3, heads = 4, dim_head = 32, img_pos_dim = 2, pos_emb_type = 'rotary'):
        super().__init__()
        self.img_pos_dim = img_pos_dim
        self.text_emb = nn.Embedding(TEXT_VOCAB, dim)
        self.img_emb = nn.Embedding(IMG_VOCAB, dim)

        self.layers = ModuleList([
            ModuleList([
                joint_feedforward(RMSNorm(dim), RMSNorm(dim)),
                joint_attention(
                    Attention(dim = dim, heads = heads, dim_head = dim_head, causal = True,  qk_rmsnorm = True, flash = True),
                    Attention(dim = dim, heads = heads, dim_head = dim_head, causal = False, qk_rmsnorm = True, flash = True),
                    modality_pos_dims = (1, img_pos_dim),
                    pos_emb_type = pos_emb_type,
                    polar_bias_uniform_init = (pos_emb_type == 'polar'),
                    inter_pos_mode = 'collapsed',
                ),
                joint_feedforward(RMSNorm(dim), RMSNorm(dim)),
                joint_feedforward(
                    FeedForward(dim, mult = 2, glu = True, swish = True),
                    FeedForward(dim, mult = 2, glu = True, swish = True),
                ),
            ])
            for _ in range(depth)
        ])

        self.final_norm = joint_feedforward(RMSNorm(dim), RMSNorm(dim))
        self.text_head = nn.Linear(dim, TEXT_VOCAB, bias = False)
        self.img_head = nn.Linear(dim, IMG_VOCAB, bias = False)

    def img_len_spec(self, grid_shape: tuple[int, int]):
        return grid_shape if self.img_pos_dim == 2 else grid_shape[0] * grid_shape[1]

    def forward_blocks(self, x, caches = None, return_caches = False, **routing):
        new_caches = []
        for layer_idx, (attn_norm, attn, ff_norm, ff) in enumerate(self.layers):
            cache = caches[layer_idx] if exists(caches) else None
            if return_caches:
                attn_out, inter = attn(attn_norm(x, **routing), cache = cache, return_intermediates = True, **routing)
                new_caches.append(inter)
            else:
                attn_out = attn(attn_norm(x, **routing), cache = cache, **routing)
            x = x + attn_out
            x = x + ff(ff_norm(x, **routing), **routing)
        x = self.final_norm(x, **routing)
        return (x, new_caches) if return_caches else x

    def forward(self, prompt, img_tokens, answer, grid_shape: tuple[int, int]):
        # feed [prompt(2), img(HxW), BOS, ans0] so answer tokens predict [ans0, ans1] causally

        answer_in = torch.cat((torch.full_like(answer[:, :1], BOS_ID), answer[:, :1]), dim = -1)
        prompt_len = size(prompt, 'b [n]')
        img_len = size(img_tokens, 'b [n]')
        answer_len = size(answer_in, 'b [n]')

        tokens = torch.cat((self.text_emb(prompt), self.img_emb(img_tokens), self.text_emb(answer_in)), dim = -2)
        routing = dict(modality_lens = (prompt_len, self.img_len_spec(grid_shape), answer_len), modality_types = (0, 1, 0))

        hidden = self.forward_blocks(tokens, **routing)
        img_logits = self.img_head(hidden[:, prompt_len : prompt_len + img_len])
        answer_logits = self.text_head(hidden[:, prompt_len + img_len :])
        return img_logits, answer_logits

    @torch.no_grad()
    def generate_answer(self, prompt, img_tokens, grid_shape: tuple[int, int]):
        # prefill [prompt, image], then decode 2 answer tokens step-by-step using KV + dual-pos cache

        batch, prompt_len = shape(prompt, 'b n')
        prefill_tokens = torch.cat((self.text_emb(prompt), self.img_emb(img_tokens)), dim = -2)
        _, caches = self.forward_blocks(
            prefill_tokens, return_caches = True,
            modality_lens = (prompt_len, self.img_len_spec(grid_shape)), modality_types = (0, 1),
        )

        next_token = torch.full((batch, 1), BOS_ID, dtype = torch.long, device = prompt.device)
        predictions = []
        for _ in range(2):
            hidden, caches = self.forward_blocks(self.text_emb(next_token), caches = caches, return_caches = True, modality_types = 0)
            next_token = self.text_head(hidden).argmax(dim = -1)
            predictions.append(next_token)
        return torch.cat(predictions, dim = -1)

# evaluation

@torch.no_grad()
def evaluate(model: JointMoT, height: int, width: int, device: torch.device, batch_size = 128):
    model.eval()
    prompt, img_tokens, answer, img_target = sample_batch(batch_size, height, width, device)
    img_logits, answer_logits = model(prompt, img_tokens, answer, (height, width))
    img_acc = (img_logits.argmax(dim = -1) == img_target).float().mean().item()
    answer_acc = (answer_logits.argmax(dim = -1) == answer).all(dim = -1).float().mean().item()
    generated = model.generate_answer(prompt, img_tokens, (height, width))
    gen_acc = (generated == answer).all(dim = -1).float().mean().item()
    return img_acc, answer_acc, gen_acc

# training

def run_train(
    device: torch.device,
    *,
    steps: int = 500,
    batch_size: int = 64,
    lr: float = 1e-3,
    dim: int = 128,
    depth: int = 3,
    seed: int = 42,
    pos_emb: str = 'rotary',
    img_pos_dim: int = 2,
):
    torch.manual_seed(seed)
    random.seed(seed)

    model = JointMoT(dim = dim, depth = depth, img_pos_dim = img_pos_dim, pos_emb_type = pos_emb).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr = lr, weight_decay = 1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = steps)

    tag = f'{pos_emb} | {"2D intra + collapsed inter" if img_pos_dim == 2 else "1D raster control"}'
    print(f'[{tag}] device={device} | params={sum(p.numel() for p in model.parameters()):,} | train=4..8 x 4..8 | OOD=10x12')

    for step in range(1, steps + 1):
        model.train()
        height, width = random.randint(4, 8), random.randint(4, 8)
        prompt, img_tokens, answer, img_target = sample_batch(batch_size, height, width, device)
        img_logits, answer_logits = model(prompt, img_tokens, answer, (height, width))

        loss_img = F.cross_entropy(rearrange(img_logits, 'b n c -> (b n) c'), rearrange(img_target, 'b n -> (b n)'))
        loss_answer = F.cross_entropy(rearrange(answer_logits, 'b n c -> (b n) c'), rearrange(answer, 'b n -> (b n)'))
        loss = loss_img + loss_answer

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 100 == 0 or step == steps:
            id_img, id_ans, id_gen = evaluate(model, 6, 6, device)
            ood_img, ood_ans, ood_gen = evaluate(model, 10, 12, device)
            print(
                f'step {step:4d} | loss={loss.item():.4f} (img={loss_img.item():.4f}, ans={loss_answer.item():.4f}) | '
                f'ID 6x6: img={id_img:.3f} ans={id_ans:.3f} kv_gen={id_gen:.3f} | '
                f'OOD 10x12: img={ood_img:.3f} ans={ood_ans:.3f} kv_gen={ood_gen:.3f}'
            )

def main(
    steps: int = 500,
    batch_size: int = 64,
    lr: float = 1e-3,
    dim: int = 128,
    depth: int = 3,
    seed: int = 42,
    pos_emb: str = 'rotary',
    compare_1d: bool = False,
):
    assert pos_emb in ('rotary', 'polar')
    device = default_device()
    assert device.type in ('cuda', 'mps'), f'train_joint.py requires fused CUDA or MPS backend, got {device}'

    common = dict(steps = steps, batch_size = batch_size, lr = lr, dim = dim, depth = depth, seed = seed, pos_emb = pos_emb)
    run_train(device, img_pos_dim = 2, **common)
    if compare_1d:
        run_train(device, img_pos_dim = 1, **common)

if __name__ == '__main__':
    fire.Fire(main)
