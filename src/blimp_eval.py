
import glob
import json
import os
from collections import defaultdict

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from data import EOS_TOKEN, PAD_TOKEN
from train import DROPOUT, EMB_DIM, MAX_SEQUENCE_LENGTH, N_HEADS, N_LAYERS, VOCAB_SIZE, get_device
from transformer import GPT2

BLIMP_DIR = os.path.join("blimp", "data")
EPOCHS = [1, 10]
BATCH_SIZE = 64


@torch.no_grad()
def sentence_logprobs(model, tok, sentences, device):
    """Total log probability of each sentence."""
    eos, pad = tok.token_to_id(EOS_TOKEN), tok.token_to_id(PAD_TOKEN)
    seqs = [[eos] + tok.encode(s.strip()).ids for s in sentences]
    x = torch.full((len(seqs), max(map(len, seqs))), pad)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)  # padding at the end: causal attention never sees it
    x = x.to(device)

    logp = F.log_softmax(model(x).float(), dim=-1)
    token_logp = logp[:, :-1].gather(-1, x[:, 1:, None]).squeeze(-1)  # log P(x[t+1] | x[:t+1])
    is_real = x[:, 1:] != pad                                          # skip the padding
    return (token_logp * is_real).sum(-1)


def evaluate_blimp(model, tok, device):
    correct, total = defaultdict(int), defaultdict(int)
    for path in sorted(glob.glob(os.path.join(BLIMP_DIR, "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            pairs = [json.loads(line) for line in f if line.strip()]
        for i in range(0, len(pairs), BATCH_SIZE):
            batch = pairs[i : i + BATCH_SIZE]
            good = sentence_logprobs(model, tok, [p["sentence_good"] for p in batch], device)
            bad = sentence_logprobs(model, tok, [p["sentence_bad"] for p in batch], device)
            for p, ok in zip(batch, (good > bad).tolist()):
                correct[p["linguistics_term"]] += ok
                total[p["linguistics_term"]] += 1

    accuracy = {t.replace("_", " "): 100 * correct[t] / total[t] for t in sorted(total)}
    return {"accuracy": accuracy, "mean": sum(accuracy.values()) / len(accuracy),
            "n_pairs": sum(total.values())}


def main():
    device = get_device()
    tok = Tokenizer.from_file(os.path.join("cache", f"tokenizer_{VOCAB_SIZE}.json"))
    model = GPT2(vocab_size=tok.get_vocab_size(), emb_dim=EMB_DIM, num_layers=N_LAYERS,
                 num_heads=N_HEADS, dropout=DROPOUT, max_len=MAX_SEQUENCE_LENGTH).to(device).eval()

    for epoch in EPOCHS:
        weights = torch.load(os.path.join("runs", f"model_epoch{epoch}.pt"), map_location=device)
        model.load_state_dict(weights)
        result = evaluate_blimp(model, tok, device)
        with open(os.path.join("runs", f"blimp_epoch{epoch}.json"), "w") as f:
            json.dump(result, f, indent=2)

        print(f"epoch {epoch}: mean {result['mean']:.1f}% over {result['n_pairs']} pairs")
        for term, acc in result["accuracy"].items():
            print(f"  {term:28s} {acc:5.1f}")


if __name__ == "__main__":
    main()
