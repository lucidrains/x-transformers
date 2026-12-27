# /// script
# dependencies = [
#   "x-transformers",
#   "torch-einops-utils",
#   "fire",
#   "torch"
# ]
# ///

# modular arithmetic grokking across logit geometries: linear vs euclidean vs hyperbolic minkowski (default c = 1.0)
# related logit-side work: Harmonic Loss (https://arxiv.org/abs/2502.01628), StableMax (https://arxiv.org/abs/2501.04697)

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from statistics import mean, pstdev
from typing import NamedTuple

import fire
import torch
import torch.nn.functional as F

from torch_einops_utils import (
    temp_eval,
    tree_map_tensor_to_device,
    trainable_parameters,
    log_table
)
from x_transformers import TransformerWrapper, Decoder, default_device

# constants

TASK_TRAIN_FRACS = dict(
    add = 0.45,
    sub = 0.55,
    mul = 0.50,
    div = 0.55
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def cast_tuple(t):
    if isinstance(t, str):
        return tuple(s.strip() for s in t.split(',') if s.strip())
    return t if isinstance(t, (tuple, list)) else (t,)

def build_heads(curvatures = (1.,), squared_ablation = False):
    heads = [
        ('linear', dict()),
        ('euclidean', dict(euclidean_logits = True)),
    ]

    if squared_ablation:
        heads.append(('minkowski_c4_sq', dict(
            minkowski_logits = True,
            logits_head_kwargs = dict(curvature = 4., squared = True)
        )))

    for c in cast_tuple(curvatures):
        c = float(c)
        heads.append((f'minkowski_c{c:g}', dict(
            minkowski_logits = True,
            logits_head_kwargs = dict(curvature = c)
        )))

    return tuple(heads)

# data

def make_modular_task(task, prime = 53, train_frac = 0.45, seed = 0):
    if task in ('mul', 'div'):
        a = torch.arange(1, prime).repeat_interleave(prime - 1)
        b = torch.arange(1, prime).repeat(prime - 1)
        inv = torch.tensor([pow(v, prime - 2, prime) for v in range(prime)])
        y = ((a * b) if task == 'mul' else (a * inv[b])) % prime
    elif task in ('add', 'sub'):
        a = torch.arange(prime).repeat_interleave(prime)
        b = torch.arange(prime).repeat(prime)
        y = ((a + b) if task == 'add' else (a - b)) % prime
    else:
        raise ValueError(f'unknown task {task!r}')

    tokens = torch.stack((a, b, torch.full_like(a, prime)), dim = -1)
    perm = torch.randperm(len(tokens), generator = torch.Generator().manual_seed(seed))
    n_train = int(train_frac * len(tokens))

    return tokens[perm[:n_train]], y[perm[:n_train]], tokens[perm[n_train:]], y[perm[n_train:]]

# model & training

@dataclass(frozen = True)
class TrialConfig:
    task: str
    head: str
    head_kwargs: dict
    seed: int
    prime: int
    train_frac: float
    dim: int
    depth: int
    heads: int
    lr: float
    wd: float
    max_steps: int
    eval_every: int
    stop_at_acc: float
    device: str
    cpu_threads: int | None

class TrialResult(NamedTuple):
    task: str
    head: str
    seed: int
    tr99: int | None
    val50: int | None
    val95: int | None
    val99: int | None
    best_acc: float

def is_no_decay(name, param):
    return param.ndim <= 1 or any(k in name for k in ('scale', 'norm', 'curvature'))

def make_optimizer(model, lr = 2e-3, wd = 1.0):
    return torch.optim.AdamW([
        dict(params = trainable_parameters(model, lambda n, p: not is_no_decay(n, p), strict = False), lr = lr, weight_decay = wd),
        dict(params = trainable_parameters(model, is_no_decay, strict = False),                        lr = lr, weight_decay = 0.)
    ], foreach = True)

def run_trial(cfg: TrialConfig) -> TrialResult:
    if cfg.device == 'cpu' and exists(cfg.cpu_threads):
        torch.set_num_threads(cfg.cpu_threads)

    device = torch.device(cfg.device)
    x_tr, y_tr, x_val, y_val = tree_map_tensor_to_device(
        make_modular_task(cfg.task, cfg.prime, cfg.train_frac, seed = 900 + cfg.seed),
        device
    )

    torch.manual_seed(cfg.seed)
    model = TransformerWrapper(
        num_tokens = cfg.prime + 1,
        logits_dim = cfg.prime,
        max_seq_len = 3,
        attn_layers = Decoder(dim = cfg.dim, depth = cfg.depth, heads = cfg.heads, attn_flash = True),
        **cfg.head_kwargs
    ).to(device)

    opt = make_optimizer(model, lr = cfg.lr, wd = cfg.wd)

    tr99 = val50 = val95 = val99 = None
    best_acc = 0.

    for step in range(1, cfg.max_steps + 1):
        loss = F.cross_entropy(model(x_tr)[:, -1], y_tr)
        opt.zero_grad(set_to_none = True)
        loss.backward()
        opt.step()

        if step % cfg.eval_every != 0:
            continue

        with temp_eval(model), torch.no_grad():
            tr_acc  = (model(x_tr)[:, -1].argmax(dim = -1) == y_tr).float().mean().item()
            val_acc = (model(x_val)[:, -1].argmax(dim = -1) == y_val).float().mean().item()

        best_acc = max(best_acc, val_acc)
        if not exists(tr99)  and tr_acc  >= 0.99: tr99  = step
        if not exists(val50) and val_acc >= 0.50: val50 = step
        if not exists(val95) and val_acc >= 0.95: val95 = step
        if not exists(val99) and val_acc >= cfg.stop_at_acc:
            val99 = step
            break

    return TrialResult(cfg.task, cfg.head, cfg.seed, tr99, val50, val95, val99, best_acc)

# experiment

def fmt_steps(values, max_steps):
    ok = [v for v in values if exists(v)]
    if not ok:
        return f'>{max_steps} (0/{len(values)})'
    return f'{mean(ok):.0f}±{pstdev(ok):.0f} ({len(ok)}/{len(values)})'

def train(
    tasks = ('add', 'sub', 'mul', 'div'),
    curvatures = (1.,),
    squared_ablation = False,
    prime = 53,
    dim = 128,
    depth = 1,
    heads = 4,
    lr = 2e-3,
    weight_decay = 1.0,
    max_steps = 4000,
    eval_every = 100,
    seeds = 3,
    stop_at_acc = 0.99,
    device = None,
    workers = 1
):
    device = str(default(device, default_device()))
    tasks = cast_tuple(tasks)
    logit_heads = build_heads(curvatures, squared_ablation)
    cpu_threads = 1 if (device == 'cpu' and workers > 1) else None

    log_table(
        device = device, workers = workers, dim = dim, depth = depth,
        heads = heads, prime = prime, lr = lr, wd = weight_decay,
        max_steps = max_steps, seeds = seeds
    )

    jobs = [
        TrialConfig(
            task = task, head = name, head_kwargs = hkw, seed = seed,
            prime = prime, train_frac = TASK_TRAIN_FRACS[task],
            dim = dim, depth = depth, heads = heads, lr = lr, wd = weight_decay,
            max_steps = max_steps, eval_every = eval_every, stop_at_acc = stop_at_acc,
            device = device, cpu_threads = cpu_threads
        )
        for task in tasks
        for name, hkw in logit_heads
        for seed in range(seeds)
    ]

    if workers > 1:
        results = []
        with ProcessPoolExecutor(max_workers = workers) as pool:
            for fut in as_completed([pool.submit(run_trial, job) for job in jobs]):
                r = fut.result()
                results.append(r)
                log_table(task = r.task, head = r.head, seed = r.seed, val99 = default(r.val99, f'>{max_steps}'), best = f'{r.best_acc * 100:.1f}%')
    else:
        results = [run_trial(job) for job in jobs]

    grouped = {}
    for r in results:
        grouped.setdefault((r.task, r.head), []).append(r)

    for task in tasks:
        table_rows = []
        linear_mean99 = None

        for name, _ in logit_heads:
            rows = grouped[(task, name)]
            ok99 = [r.val99 for r in rows if exists(r.val99)]
            mean99 = mean(ok99) if len(ok99) == len(rows) else None

            if name == 'linear':
                linear_mean99 = mean99

            speedup = f'{linear_mean99 / mean99:.2f}x' if (exists(linear_mean99) and exists(mean99) and name != 'linear') else '-'
            table_rows.append(dict(
                head = name,
                tr99 = fmt_steps([r.tr99 for r in rows], max_steps),
                val50 = fmt_steps([r.val50 for r in rows], max_steps),
                val95 = fmt_steps([r.val95 for r in rows], max_steps),
                val99 = fmt_steps([r.val99 for r in rows], max_steps),
                best = f'{mean(r.best_acc for r in rows) * 100:.1f}%',
                speedup = speedup
            ))

        log_table(
            table_rows,
            title = f'\n=== {task} mod {prime} (train={TASK_TRAIN_FRACS[task]:.0%}, stop>={stop_at_acc:.0%}) ==='
        )

if __name__ == '__main__':
    fire.Fire(train)
