"""
Experiment 1 figures, drawn from runs/log.json (written by train.py):
    runs/loss_1epoch.png    training and validation loss during the first epoch
    runs/loss_all.png       training and validation loss over all epochs

Run: python plot_loss.py
"""

import json
import os

import matplotlib.pyplot as plt

LOG_PATH = os.path.join("runs", "log.json")
TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"
INK, SECONDARY_INK, GRID = "#191919", "#666666", "#e7e7e7"


def plot(log, max_step, title, path):
    train = [(s, l) for s, l in log["train"] if s <= max_step]
    val = [(s, l) for s, l in log["val"] if s <= max_step]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)

    # the lowest point of each curve: a star on the curve, value and step in the legend
    for points, color, name, style in [
        (train, TRAIN_COLOR, "training loss", dict(linewidth=1)),
        (val, VAL_COLOR, "validation loss", dict(linewidth=2, marker="o", markersize=5)),
    ]:
        s, l = min(points, key=lambda p: p[1])
        ax.plot(*zip(*points), color=color, label=f"{name} (min {l:.3f} at step {s})", **style)
        ax.plot(s, l, marker="*", markersize=13, color=color, markeredgecolor=INK, zorder=5)

    ax.set_title(title, color=INK, loc="left")
    ax.set_xlabel("optimizer step", color=SECONDARY_INK)
    ax.set_ylabel("cross-entropy loss", color=SECONDARY_INK)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=SECONDARY_INK)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.margins(y=0.12)
    ax.legend(frameon=False, labelcolor=SECONDARY_INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    with open(LOG_PATH) as f:
        log = json.load(f)
    last_step = log["train"][-1][0]
    n_epochs = round(last_step / log["steps_per_epoch"])
    plot(log, log["steps_per_epoch"], "Training and validation loss, 1 epoch",
         os.path.join("runs", "loss_1epoch.png"))
    plot(log, last_step, f"Training and validation loss, {n_epochs} epochs",
         os.path.join("runs", "loss_all.png"))
