# ATNLP Assignment 2: Re-implementing GPT and Pretraining on BabyLM

This project re-implements a GPT-2 style decoder-only Transformer in PyTorch, pretrains it on the
BabyLM-2026 Strict-Small dataset, and evaluates it in two experiments:

1. **Experiment 1:** training and validation loss during pretraining (1 and 10 epochs).
2. **Experiment 2:** accuracy on the BLiMP benchmark of linguistic minimal pairs, after 1 and 10 epochs.

The ZIP file already contains the tokenizer, the encoded data, the BLiMP data, the trained model
weights and all results. You can either **use these directly** (Option A, no training needed) or
**reproduce everything from scratch** (Option B).

## Project structure

```
project/
├── README.md
├── requirements.txt          packages (CPU, Apple Silicon, Linux + NVIDIA GPU)
├── requirements-gpu.txt      packages with the CUDA build of PyTorch (Windows/Linux + NVIDIA GPU)
└── src/                      run all commands from this folder
    ├── transformer.py        model: MultiHeadAttention, TransformerBlock, GPT2 (Task 1)
    ├── data.py               data pipeline: BabyLM download, BPE tokenizer, data loaders
    ├── train.py              Experiment 1: pretraining, loss logging, checkpoints
    ├── plot_loss.py          Experiment 1 figures
    ├── blimp_eval.py         Experiment 2: BLiMP evaluation
    ├── plot_blimp.py         Experiment 2 figures
    ├── cache/                tokenizer_8000.json, ids_8000.npy (tokenizer and encoded data)
    ├── blimp/data/           BLiMP data (67 .jsonl files)
    └── runs/                 model weights, loss log, BLiMP results, figures
```

## Setup

Python 3.10 or newer. From the project folder, create an environment:

```bash
conda create -n atnlp python=3.11
conda activate atnlp
```

Then install the packages with **one** of the two files:

| Your computer | Command |
|---|---|
| CPU only, Apple Silicon, or Linux with an NVIDIA GPU | `pip install -r requirements.txt` |
| Windows (or Linux) with an NVIDIA GPU | `pip install -r requirements-gpu.txt` |

On Windows, the default PyTorch package from PyPI is CPU-only. `requirements-gpu.txt` installs the
CUDA 12.8 build from download.pytorch.org instead. It needs only the NVIDIA driver (no CUDA
Toolkit): `nvidia-smi` should show "CUDA Version" 12.8 or higher, otherwise update the driver.
For a GTX 10 series or older GPU, replace `cu128` with `cu126` in both lines of that file.

Check that PyTorch sees the GPU (should print `True`):

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

The scripts automatically use an NVIDIA GPU (CUDA) or Apple Silicon (MPS) when available, and fall
back to the CPU otherwise.

All scripts use paths relative to `src/` (`cache/`, `runs/`, `blimp/`), so **always run them from
inside `src/`**:

```bash
cd src
```

## Option A: Use the included results directly

No training and no internet connection are needed. This option uses the included files:

| File | Content |
|---|---|
| `cache/tokenizer_8000.json` | trained BPE tokenizer |
| `runs/model_epoch1.pt`, `runs/model_epoch10.pt` | model weights after 1 and 10 epochs |
| `runs/log.json` | training and validation losses of our run |
| `runs/blimp_epoch1.json`, `runs/blimp_epoch10.json` | our BLiMP results |
| `blimp/data/*.jsonl` | BLiMP data |

**Re-draw the figures from our results** (takes a few seconds):

```bash
python plot_loss.py     # runs/loss_1epoch.png, runs/loss_all.png
python plot_blimp.py    # runs/blimp_epoch1.png, runs/blimp_epoch10.png, runs/blimp_compare.png
```

**Re-run the BLiMP evaluation with the included weights** (a few minutes; overwrites
`runs/blimp_epoch*.json` and should reproduce our numbers), then re-draw its figures:

```bash
python blimp_eval.py
python plot_blimp.py
```

> **Do not run `train.py` in this option.** It trains a new model from scratch and overwrites the
> included weights and `runs/log.json`.

## Option B: Reproduce everything from scratch

### Step 1: Start from an empty state

Move or delete the included results, so that nothing is reused:

```bash
# inside src/; on Windows, delete the folders in the file explorer instead
rm -rf runs cache
```

If `blimp/data/` is missing, download BLiMP into `src/`:

```bash
git clone https://github.com/alexwarstadt/blimp
```

### Step 2: Train the model (Experiment 1)

```bash
python train.py
```

On the first run, `train.py` calls `data.py`, which:

1. downloads `BabyLM-community/BabyLM-2026-Strict-Small` from the Hugging Face Hub (about 54 MB);
2. trains a byte-level BPE tokenizer with a vocabulary of 8000 on the training data;
3. encodes all lines and stores the tokenizer and token ids in `cache/` (later runs reuse them).

Then it trains for 10 epochs with the hyperparameters of the assignment:

| Parameter | Value |
|---|---|
| Embedding dimension | 512 |
| Layers / attention heads | 4 / 8 |
| Max sequence length | 256 |
| Dropout | 0.1 |
| Vocabulary size | 8000 |
| Optimizer | Adam, learning rate 3e-4 |
| Batch size | 32 |
| Gradient clipping | 1.0 |
| Validation split | 5% (random) |
| Seed | 42 |
| Epochs | 10 |

The training loss is logged at every optimizer step; the validation loss before training, every 500
steps, and at the end of every epoch. Before training, the validation loss should be about
ln(8000) ≈ 8.99. According to the assignment, one epoch takes about 16.5 minutes on an Apple M1, so
10 epochs take close to 3 hours; on a CPU it is much slower.

Output files in `runs/`:

| File | Content |
|---|---|
| `model_epoch{1..10}.pt` | model weights after each epoch |
| `last.pt` | model, optimizer and progress, for resuming |
| `log.json` | all training and validation losses |

**Resuming:** if training is interrupted, set `RESUME = True` at the top of `train.py` and run it
again. Training continues from the last completed epoch and gives the same result as an
uninterrupted run.

### Step 3: Loss curves

```bash
python plot_loss.py
```

Saves `runs/loss_1epoch.png` (first epoch) and `runs/loss_all.png` (all 10 epochs). The lowest point
of each curve is marked with a star; its value and step are shown in the legend.

### Step 4: BLiMP evaluation (Experiment 2)

```bash
python blimp_eval.py
python plot_blimp.py
```

`blimp_eval.py` evaluates `runs/model_epoch1.pt` and `runs/model_epoch10.pt` on all 67,000 minimal
pairs, prints the accuracy for each of the 13 linguistic terms, and saves
`runs/blimp_epoch1.json` and `runs/blimp_epoch10.json`. `plot_blimp.py` draws the accuracy per term
for each checkpoint (with the 50% chance level and the mean) and a chart comparing both.

## Implementation details

**Model.** A GPT-2 style decoder with pre-layer normalization (`transformer.py`). As in GPT-2, the
output layer shares its weight matrix with the token embedding (weight tying).

**Tokenizer.** Byte-level BPE (vocabulary 8000) trained from scratch with the Hugging Face
`tokenizers` library on all lines of the BabyLM training set, including the text that later forms the
validation segments. Special tokens: `<pad>` (id 0) and `<|endoftext|>` (EOS, id 1).

**Using all sequences.** Every non-empty line is encoded and followed by an EOS token. All lines are
concatenated in their original order into one token stream, which is cut into windows of 256 tokens
(`PackedDataset` in `data.py`). Lines longer than 256 tokens continue in the next window, so nothing
is truncated, and every token except the first is a prediction target exactly once. Only the last
window is padded; its padding targets are set to -100 and ignored by the loss. Because padding only
occurs at the end of a window, causal attention never lets a real token see it, so no padding mask
is needed.

**Validation split.** A random 5% of the windows (seed 42), rather than 5% of the lines. Keeping the
original line order means that a window usually contains related text (for example consecutive
turns of one conversation), and the validation windows are built the same way as the training
windows.

**Validation loss.** Cross-entropy averaged over all predicted tokens of the validation set.

**BLiMP scoring.** Each sentence is scored as `EOS + sentence`, matching the training data, where
every line follows an EOS. Its log probability is the sum of the log probabilities of its tokens.
`sentence_good` and `sentence_bad` are scored in separate forward passes, and a pair counts as
correct when the good sentence has the higher log probability. Sentences are scored in batches with
padding at the end, which gives exactly the same decisions as scoring one sentence at a time.
Accuracy is computed per `linguistics_term`; the reported mean is the average over the 13 terms.

## Results

Our model has 16.8M parameters. Reference values from the assignment are in brackets.

**Experiment 1:** validation loss

| Checkpoint | Validation loss |
|---|---|
| Before training | 9.05 |
| After 1 epoch (2,004 steps) | 3.53 (3.60) |
| After 10 epochs (20,040 steps) | 2.87 (2.86) |

Before training, the loss is close to ln(8000) ≈ 8.99, the value for random guessing over 8,000 tokens.

**Experiment 2:** BLiMP mean accuracy over the 13 linguistic terms

| Checkpoint | Mean accuracy |
|---|---|
| After 1 epoch | 58.9% (58.7%) |
| After 10 epochs | 67.0% (68.2%) |

The loss curves and the per-term BLiMP charts are in `runs/`.

## Troubleshooting

- **`ModuleNotFoundError` for `data`, `train` or `transformer`:** run the scripts from inside `src/`.
- **`RuntimeError: Numpy is not available`:** the installed PyTorch does not match the NumPy
  version. Reinstall the packages as described in Setup, then restart the Python process.
- **`torch.cuda.is_available()` prints `False` on a computer with an NVIDIA GPU:** a CPU-only
  PyTorch is installed. Run `pip install -r requirements-gpu.txt`, which replaces it.
- **Changed the data processing?** Delete `cache/`, otherwise the old tokenizer and token ids are
  reused.
