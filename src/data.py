import math
import os

import numpy as np
import torch
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.implementations import ByteLevelBPETokenizer
from torch.utils.data import DataLoader, Dataset, random_split

DATASET_NAME = "BabyLM-community/BabyLM-2026-Strict-Small"
PAD_TOKEN = "<pad>"
EOS_TOKEN = "<|endoftext|>"
IGNORE_INDEX = -100  # cross_entropy skips targets with this value


def load_texts():
    ds = load_dataset(DATASET_NAME, split="train")
    return [t.strip() for t in ds["text"] if t.strip()]


def train_tokenizer(texts, vocab_size, path):
    tok = ByteLevelBPETokenizer()
    tok.train_from_iterator(texts, vocab_size=vocab_size, min_frequency=2,
                            special_tokens=[PAD_TOKEN, EOS_TOKEN])  # PAD = 0, EOS = 1
    tok.save(path)
    return Tokenizer.from_file(path)


def encode_texts(texts, tok, eos_id, chunk=10_000):
    """Encode each line, append EOS after it, and concatenate everything."""
    ids = []
    for i in range(0, len(texts), chunk):  # encode in batches to save memory
        for enc in tok.encode_batch(texts[i : i + chunk]):
            ids.extend(enc.ids)
            ids.append(eos_id)
    return np.array(ids, dtype=np.uint16)  # vocab < 65536 fits in 2 bytes


class PackedDataset(Dataset):
    """Cuts one token stream into windows of block_size tokens.

    Window i takes block_size + 1 consecutive tokens: x = the first block_size,
    y = the last block_size (x shifted by one). The last window is padded:
    x with PAD, y with IGNORE_INDEX, so the padding is not in the loss.
    """

    def __init__(self, ids, block_size, pad_id):
        self.ids = torch.from_numpy(ids.astype(np.int64))
        self.block = block_size
        self.pad = pad_id

    def __len__(self):
        return math.ceil((len(self.ids) - 1) / self.block)

    def __getitem__(self, i):
        chunk = self.ids[i * self.block : (i + 1) * self.block + 1]
        x = torch.full((self.block,), self.pad)      # template filled with PAD
        y = torch.full((self.block,), IGNORE_INDEX)  # template filled with -100
        n = len(chunk) - 1                           # = block_size except in the last window
        x[:n] = chunk[:-1]
        y[:n] = chunk[1:]
        return x, y


def build_dataloaders(cache_dir="cache", vocab_size=8000, block_size=256,
                      batch_size=32, val_frac=0.05, seed=42):
    """Returns (tokenizer, train_loader, val_loader)."""
    os.makedirs(cache_dir, exist_ok=True)
    tok_path = os.path.join(cache_dir, f"tokenizer_{vocab_size}.json")
    ids_path = os.path.join(cache_dir, f"ids_{vocab_size}.npy")

    if os.path.exists(tok_path) and os.path.exists(ids_path):
        tok, ids = Tokenizer.from_file(tok_path), np.load(ids_path)
    else:
        texts = load_texts()
        tok = train_tokenizer(texts, vocab_size, tok_path)
        ids = encode_texts(texts, tok, tok.token_to_id(EOS_TOKEN))
        np.save(ids_path, ids)

    full = PackedDataset(ids, block_size, tok.token_to_id(PAD_TOKEN))
    # fixed generator -> the same 5% of windows is held out on every run
    train_ds, val_ds = random_split(full, [1 - val_frac, val_frac],
                                    generator=torch.Generator().manual_seed(seed))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)  # shuffles windows, not lines
    val_dl = DataLoader(val_ds, batch_size=batch_size)
    return tok, train_dl, val_dl
