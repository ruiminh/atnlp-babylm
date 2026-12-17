

import json
import os

import matplotlib.pyplot as plt
import numpy as np

EPOCHS = [1, 10]
COLORS = {1: "#257de0", 10: "#f47230"}  # one color per model, the same in every figure
INK, SECONDARY_INK, GRID = "#191919", "#666666", "#e7e7e7"
# value labels at the bar ends; the white box keeps them readable on top of the dashed lines
LABEL_STYLE = dict(fmt="%.1f", padding=3, color=SECONDARY_INK,
                   bbox=dict(facecolor="white", edgecolor="none", pad=0.5))


def load(epoch):
    with open(os.path.join("runs", f"blimp_epoch{epoch}.json")) as f:
        return json.load(f)


def finish(fig, ax, title, path):
    """Shared layout: chance line, axes, legend outside on the right, save."""
    ax.axvline(50, color=SECONDARY_INK, linestyle="--", linewidth=1, label="chance (50%)")
    ax.set_title(title, color=INK, loc="left")
    ax.set_xlim(0, 100)
    ax.set_xlabel("accuracy (%)", color=SECONDARY_INK)
    ax.invert_yaxis()  # first term at the top
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SECONDARY_INK)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.legend(frameon=False, labelcolor=SECONDARY_INK, fontsize=8,
              loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


def plot_single(epoch):
    r = load(epoch)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    bars = ax.barh(list(r["accuracy"]), list(r["accuracy"].values()), height=0.7, color=COLORS[epoch])
    ax.bar_label(bars, fontsize=8, **LABEL_STYLE)
    ax.axvline(r["mean"], color=INK, linestyle="--", linewidth=1, label=f"mean ({r['mean']:.1f}%)")
    finish(fig, ax, f"BLiMP accuracy by linguistic term, {epoch} epoch{'s' if epoch > 1 else ''}",
           os.path.join("runs", f"blimp_epoch{epoch}.png"))


def plot_compare():
    results = {e: load(e) for e in EPOCHS}
    terms = list(results[EPOCHS[0]]["accuracy"])
    y, h = np.arange(len(terms)), 0.4  # each term gets one bar per model, side by side
    fig, ax = plt.subplots(figsize=(9, 6.5), dpi=150)
    for k, e in enumerate(EPOCHS):
        r = results[e]
        bars = ax.barh(y + (k - 0.5) * h, [r["accuracy"][t] for t in terms], height=h * 0.9,
                       color=COLORS[e], label=f"{e} epoch{'s' if e > 1 else ''} (mean {r['mean']:.1f}%)")
        ax.bar_label(bars, fontsize=7, **LABEL_STYLE)
    ax.set_yticks(y, terms)
    finish(fig, ax, "BLiMP accuracy by linguistic term", os.path.join("runs", "blimp_compare.png"))


if __name__ == "__main__":
    for epoch in EPOCHS:
        plot_single(epoch)
    plot_compare()
