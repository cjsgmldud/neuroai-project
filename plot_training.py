import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="connectome", help="folder name inside runs/")
parser.add_argument("--window", type=int, default=25, help="moving-average window (episodes)")
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(BASE, "runs", args.run)
MAX_LEN, THRESHOLD, STREAK = 500, 475, 3      # same criterion as train_connectome.py

train = pd.read_csv(os.path.join(RUN, "train_log.csv"))
ev = pd.read_csv(os.path.join(RUN, "eval_log.csv"))


def convergence_episode(ev):
    """First evaluation episode of the first run of STREAK evaluations at or above THRESHOLD."""
    streak = 0
    for i, length in enumerate(ev.length_mean):
        streak = streak + 1 if length >= THRESHOLD else 0
        if streak == STREAK:
            return int(ev.episode.iloc[i - STREAK + 1])
    return None


conv = convergence_episode(ev)
grey, blue, orange, red, green = "#a0aec0", "#2b6cb0", "#dd6b20", "#c53030", "#2f855a"

fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
panels = [(ax[0], "reward", "reward_mean", "reward_sd", "Episode reward", "Reward"),
          (ax[1], "length", "length_mean", "length_sd", "Steps survived", "Episode length")]
for a, col, ev_mean, ev_sd, ylabel, title in panels:
    a.plot(train.episode, train[col], color=grey, lw=0.6, label="training episode")
    a.plot(train.episode, train[col].rolling(args.window).mean(), color=blue, lw=2,
           label=f"training, {args.window}-episode avg")
    a.errorbar(ev.episode, ev[ev_mean], yerr=ev[ev_sd], color=orange, marker="o", ms=4,
               capsize=3, ls="none", label="evaluation (mean ± SD)")
    if conv is not None:
        a.axvline(conv, color=green, lw=1.5)
    a.set(ylabel=ylabel, title=title)
    a.spines[["top", "right"]].set_visible(False)

ax[1].axhline(THRESHOLD, ls="--", color=red, lw=1)
ax[1].text(train.episode.min(), THRESHOLD - 35, f"convergence threshold ({THRESHOLD} / {MAX_LEN})",
           fontsize=8, color=red)
if conv is not None:
    ax[1].text(conv + 0.01 * train.episode.max(), 120, f"converged\nepisode {conv}", fontsize=8, color=green)
ax[0].legend(fontsize=8, loc="upper left")
ax[1].set_xlabel("Training episode")
name = "Shuffled connectome (control)" if args.run == "shuffled" else "Connectome"
fig.suptitle(f"{name}: DQN lane following from camera images", fontsize=12, fontweight="bold")
fig.tight_layout()

out = os.path.join(RUN, "training_curves.png")
fig.savefig(out, dpi=200)
print(f"Saved {out} | {len(train)} episodes, {len(ev)} evaluations, converged at episode {conv}")