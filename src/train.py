import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.data import IGNORE_INDEX, build_dataloaders
from transformer import GPT2

# hyperparameters (assignment)
EMB_DIM = 512
N_LAYERS = 4
N_HEADS = 8
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1
VOCAB_SIZE = 8000
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
GRAD_CLIP = 1.0
SEED = 42

# run settings
EPOCHS = 10
EVAL_EVERY = 500   # optimizer steps between validation runs
OUT_DIR = "runs"
RESUME = False     # True: continue from runs/last.pt (e.g. after a Colab disconnect)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lm_loss(logits, y, reduction="mean"):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                           ignore_index=IGNORE_INDEX, reduction=reduction)


@torch.no_grad()
def evaluate(model, val_dl, device):
    """Average loss per predicted token over the whole validation set."""
    model.eval()
    total, n_tokens = 0.0, 0
    for x, y in val_dl:
        x, y = x.to(device), y.to(device)
        total += lm_loss(model(x), y, reduction="sum").item()
        n_tokens += (y != IGNORE_INDEX).sum().item()
    model.train()
    return total / n_tokens


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = get_device()
    os.makedirs(OUT_DIR, exist_ok=True)

    tok, train_dl, val_dl = build_dataloaders(vocab_size=VOCAB_SIZE, block_size=MAX_SEQUENCE_LENGTH,
                                              batch_size=BATCH_SIZE, seed=SEED)
    model = GPT2(vocab_size=tok.get_vocab_size(), emb_dim=EMB_DIM, num_layers=N_LAYERS,
                 num_heads=N_HEADS, dropout=DROPOUT, max_len=MAX_SEQUENCE_LENGTH).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    log = {"steps_per_epoch": len(train_dl), "train": [], "val": []}  # lists of [step, loss]
    step, start_epoch = 0, 1
    if RESUME:
        state = torch.load(os.path.join(OUT_DIR, "last.pt"), map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])  # same shuffling as an uninterrupted run
        step, start_epoch, log = state["step"], state["epoch"] + 1, state["log"]
    else:
        log["val"].append([0, evaluate(model, val_dl, device)])

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device {device} | {n_params / 1e6:.1f}M parameters | {len(train_dl)} steps per epoch"
          f" | val loss at step {step}: {log['val'][-1][1]:.4f}")

    model.train()
    for epoch in range(start_epoch, EPOCHS + 1):
        t0 = time.time()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = lm_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            step += 1
            log["train"].append([step, loss.item()])
            if step % EVAL_EVERY == 0:
                log["val"].append([step, evaluate(model, val_dl, device)])
                recent = np.mean([l for _, l in log["train"][-EVAL_EVERY:]])
                print(f"step {step:6d} | train (avg last {EVAL_EVERY}) {recent:.4f}"
                      f" | val {log['val'][-1][1]:.4f}")

        if log["val"][-1][0] != step:  # always evaluate at the end of an epoch
            log["val"].append([step, evaluate(model, val_dl, device)])
        seconds = time.time() - t0
        tokens_per_s = len(train_dl) * BATCH_SIZE * MAX_SEQUENCE_LENGTH / seconds
        print(f"epoch {epoch} done | val {log['val'][-1][1]:.4f}"
              f" | {seconds / 60:.1f} min | {tokens_per_s:,.0f} tokens/s")

        torch.save(model.state_dict(), os.path.join(OUT_DIR, f"model_epoch{epoch}.pt"))
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "rng": torch.get_rng_state(), "step": step, "epoch": epoch, "log": log},
                   os.path.join(OUT_DIR, "last.pt"))
        with open(os.path.join(OUT_DIR, "log.json"), "w") as f:
            json.dump(log, f)


if __name__ == "__main__":
    main()