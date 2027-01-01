# /// script
# dependencies = [
#   "accelerate",
#   "einops",
#   "fire",
#   "numpy",
#   "tqdm",
#   "x-transformers>=2.12.0",
# ]
# ///

from x_transformers import TransformerWrapper, Decoder
from x_transformers.autoregressive_wrapper import AutoregressiveWrapper

import fire
import random
import tqdm
import gzip
import numpy as np
import torch
from einops import rearrange
from torch.utils.data import DataLoader, Dataset

from accelerate import Accelerator

# constants

NUM_BATCHES = int(1e5)
BATCH_SIZE = 4
GRADIENT_ACCUMULATE_EVERY = 4
LEARNING_RATE = 1e-4
GENERATE_EVERY  = 500
GENERATE_LENGTH = 256
SEQ_LEN = 256

VALIDATE_EVERY  = 250
VALIDATE_SEQ_LENS = (256, 512, 1024, 2048, 4096)

# helpers

def cycle(loader):
    while True:
        for data in loader:
            yield data

def decode_token(token):
    return str(chr(max(32, token)))

def decode_tokens(tokens):
    return ''.join(list(map(decode_token, tokens)))

class TextSamplerDataset(Dataset):
    def __init__(self, data, seq_len):
        super().__init__()
        self.data = data
        self.seq_len = seq_len

    def __getitem__(self, index):
        rand_start = torch.randint(0, self.data.size(0) - self.seq_len - 1, (1,))
        full_seq = self.data[rand_start: rand_start + self.seq_len + 1].long()
        return full_seq

    def __len__(self):
        return self.data.size(0) // self.seq_len

def train(
    pos_emb: str = 'polar',
    rel_pos_emb_max_past: int | None = None,
    num_batches: int = NUM_BATCHES,
    val_batches: int = 16,
    seed: int = 42,
    mixed_precision: str = 'no',
    generate: bool = True
):
    assert pos_emb in ('polar', 'rotary')

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # accelerator

    accelerator = Accelerator(mixed_precision = mixed_precision)

    # instantiate GPT-like decoder model

    model = TransformerWrapper(
        num_tokens = 256,
        max_seq_len = SEQ_LEN,
        use_abs_pos_emb = False,
        attn_layers = Decoder(
            dim = 512,
            depth = 6,
            heads = 8,
            polar_pos_emb = pos_emb == 'polar',
            rotary_pos_emb = pos_emb == 'rotary',
            dynamic_pos_bias = False,
            attn_flash = True,
            attn_rel_pos_emb_max_past = rel_pos_emb_max_past
        )
    )

    model = AutoregressiveWrapper(model)

    # prepare enwik8 data

    with gzip.open('./data/enwik8.gz') as file:
        data = np.frombuffer(file.read(int(95e6)), dtype=np.uint8).copy()
        train_x, valid_x = np.split(data, [int(90e6)])
        data_train, data_val = torch.from_numpy(train_x), torch.from_numpy(valid_x)

    train_dataset = TextSamplerDataset(data_train, SEQ_LEN)
    train_loader  = DataLoader(train_dataset, batch_size = BATCH_SIZE, drop_last = True)

    val_dataset_generate = TextSamplerDataset(data_val, SEQ_LEN)

    # optimizer

    optim = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)

    # prepare

    model, optim, train_loader = accelerator.prepare(model, optim, train_loader)

    train_loader = cycle(train_loader)

    # fixed validation batches per sequence length for apples-to-apples length extrapolation eval

    val_rng = torch.Generator().manual_seed(seed + 1000)
    val_batches_by_len = dict()

    for valid_seq_len in VALIDATE_SEQ_LENS:
        starts = torch.randint(0, data_val.size(0) - valid_seq_len - 1, (val_batches,), generator = val_rng)
        val_batches_by_len[valid_seq_len] = [
            rearrange(data_val[start : start + valid_seq_len + 1].long(), 'n -> 1 n')
            for start in starts.tolist()
        ]

    # training

    torch.manual_seed(seed + 1)

    for i in tqdm.tqdm(range(num_batches), mininterval=10., desc='training'):
        model.train()

        for _ in range(GRADIENT_ACCUMULATE_EVERY):
            data = next(train_loader)
            loss = model(data)
            accelerator.backward(loss / GRADIENT_ACCUMULATE_EVERY)

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 0.5)

            optim.step()
            optim.zero_grad()

        if i % 10 == 0:
            accelerator.print(f'training loss: {loss.item()}')

        if (i > 0 and i % VALIDATE_EVERY == 0) or i == num_batches - 1:
            accelerator.print(f'\n[step {i + 1}] validation losses (pos={pos_emb}, rel_pos_emb_max_past={rel_pos_emb_max_past}):')

            model.eval()
            with torch.inference_mode():
                for valid_seq_len in VALIDATE_SEQ_LENS:
                    losses = [model(val_batch.to(accelerator.device)).item() for val_batch in val_batches_by_len[valid_seq_len]]
                    accelerator.print(f'[{valid_seq_len}]:\t {sum(losses) / len(losses):.4f}')

            accelerator.print('')

        if generate and i > 0 and i % GENERATE_EVERY == 0:
            model.eval()
            unwrapped_model = accelerator.unwrap_model(model)

            inp = random.choice(val_dataset_generate)[:-1]
            inp = inp.to(accelerator.device)
            prime = decode_tokens(inp)
            accelerator.print(f'{prime} \n\n {"*" * 100}')

            sample = unwrapped_model.generate(
                prompts = inp,
                seq_len = GENERATE_LENGTH,
                cache_kv = True
            )

            output_str = decode_tokens(sample)
            accelerator.print(f'{output_str}\n\n')

if __name__ == '__main__':
    fire.Fire(train)
