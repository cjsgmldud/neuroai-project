"""Learning curves, one panel per model, with the baseline as a gray reference in every panel.

  python plot_learning_curves.py                         # the 8 models sent to the robot, round g99, seed 0
  python plot_learning_curves.py --seed 1
  python plot_learning_curves.py --tag g99x              # continued training (200k steps)
  python plot_learning_curves.py --models baseline apl_topk all_trainable_rs1 --out my_curves.png

Also saves an overlay version (all models on one panel): ..._overlay.png (turn off with --no_overlay).

Line: episode length during training (50-episode average). Faint dots: evaluations during training
(5 starts, no exploration). Big dot: the best evaluation = checkpoints/best.pt = what export_model.py exports.
Saves runs/learning_curves_<tag>_s<seed>.png unless --out is given.
"""
import os, argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHARED = ["baseline", "apl_topk", "apl_conn", "apl_conn_ct", "ln_apl_conn_ct",
          "baseline_dopamine", "apl_topk_dopamine", "all_trainable_rs1"]
INFO = {  # base name: (panel title, group)
    "baseline": ("Baseline (no APL)", "Baseline"),
    "apl_topk": ("+APL, top 10%", "Aim 1"),
    "apl_conn": ("+APL, connectome", "Aim 1"),
    "apl_conn_ct": ("+APL, connectome, per-class gain", "Aim 1"),
    "ln": ("+LN", "Aim 1"),
    "ln_apl_topk": ("+LN +APL top 10%", "Aim 1"),
    "ln_apl_conn": ("+LN +APL connectome", "Aim 1"),
    "ln_apl_conn_ct": ("+LN +APL connectome, per-class gain", "Aim 1"),
    "baseline_dopamine": ("Dopamine, no APL", "Aim 2"),
    "apl_topk_dopamine": ("Dopamine, +APL top 10%", "Aim 2"),
    "all_trainable_rs1": ("All-trainable (non-bio)", "Aim 3"),
    "all_trainable_rs01": ("All-trainable, reward ×0.1", "Aim 3"),
    "all_trainable": ("All-trainable, reward ×0.01", "Aim 3"),
}
COL = {"Baseline": "#8a919c", "Aim 1": "#257de0", "Aim 2": "#f47230", "Aim 3": "#00b894"}   # validated palette
DASH = {"apl_conn": (0, (4, 2)), "apl_conn_ct": (0, (1.5, 1.5)), "ln_apl_conn_ct": (0, (5, 1.5, 1.5, 1.5)),
        "ln": (0, (4, 2)), "ln_apl_topk": (0, (1.5, 1.5)), "ln_apl_conn": (0, (5, 1.5, 1.5, 1.5)),
        "baseline_dopamine": (0, (4, 2)), "all_trainable_rs01": (0, (4, 2)), "all_trainable": (0, (1.5, 1.5))}
INK, MUTED, GRID, REF = "#1f2430", "#5b6270", "#e6e8ec", "#c3c7ce"

parser = argparse.ArgumentParser()
parser.add_argument("--tag", default="g99")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--models", nargs="*", default=SHARED)
parser.add_argument("--window", type=int, default=50, help="episodes in the moving average")
parser.add_argument("--explore_k", type=float, default=60, help="end of exploration decay (thousand steps), shaded")
parser.add_argument("--title", default=None)
parser.add_argument("--out", default=None)
parser.add_argument("--no_overlay", action="store_true", help="skip the one-panel overlay figure")
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")
T = f"_{args.tag}" if args.tag != "none" else ""
OUT = args.out or os.path.join(RUNS, f"learning_curves{T}_s{args.seed}.png")
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#9aa1ab", "axes.labelcolor": "#2d3340",
                     "xtick.color": "#4a5160", "ytick.color": "#2d3340"})


def load(b):
    run = os.path.join(RUNS, f"{b}{T}_s{args.seed}")
    if not os.path.exists(os.path.join(run, "train_log.csv")):
        return None
    tr = pd.read_csv(os.path.join(run, "train_log.csv"))
    tr["smooth"] = tr.length.rolling(args.window, min_periods=args.window // 2).mean()
    ev = pd.read_csv(os.path.join(run, "eval_log.csv"))
    best = ev.sort_values(["length_mean", "reward_mean"]).iloc[-1]          # same rule as train.py's best.pt
    start = pd.read_json(os.path.join(run, "config.json"), typ="series").get("start_step", 0) or 0
    return tr, ev, best, start


data = {b: load(b) for b in args.models}
missing = [b for b, d in data.items() if d is None]
if missing:
    print("skipped (no run found): " + ", ".join(f"{b}{T}_s{args.seed}" for b in missing))
models = [b for b in args.models if data[b] is not None]
if not models:
    raise SystemExit("No runs found.")
ref = load("baseline")

ncol = 4 if len(models) > 6 else (3 if len(models) > 4 else len(models))
nrow = -(-len(models) // ncol)
fig, axs = plt.subplots(nrow, ncol, figsize=(3.25 * ncol, 3.1 * nrow + 0.4), sharex=True, sharey=True, squeeze=False)
xmax = max(d[0].total_steps.iloc[-1] for d in data.values() if d) / 1000
for k, ax in enumerate(axs.ravel()):
    if k >= len(models):
        ax.axis("off")
        continue
    b = models[k]
    tr, ev, best, start = data[b]
    title, g = INFO.get(b, (b, "Aim 1"))
    c = COL[g]
    ax.axvspan(0, args.explore_k, color="#f3f4f6", zorder=0)
    if start:
        ax.axvline(start / 1000, color=MUTED, lw=1, ls=":")
    if ref is not None and b != "baseline":
        ax.plot(ref[0].total_steps / 1000, ref[0].smooth, color=REF, lw=1.5, label="baseline (gradient, no APL)")
    ax.plot(ev.total_steps / 1000, ev.length_mean, "o", ms=3.5, color=c, alpha=.35, mew=0,
            label="evaluation (5 starts, no exploration)")
    ax.plot(tr.total_steps / 1000, tr.smooth, color=c, lw=2, label=f"training ({args.window}-episode average)")
    ax.plot(best.total_steps / 1000, best.length_mean, "o", ms=8, color=c, mec="white", mew=2, zorder=5,
            label="best evaluation = exported checkpoint")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK)
    ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, xmax); ax.set_ylim(0, 520)
for ax in axs[-1]:
    ax.set_xlabel("Training steps (k)")
for row in axs:
    row[0].set_ylabel("Episode length (steps)")
handles, labels = axs[0][1 if len(models) > 1 else 0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.04))
fig.suptitle(args.title or f"Learning curves (round '{args.tag}', seed {args.seed})", x=0.01, ha="left",
             fontsize=13, fontweight="bold", color=INK)
note = "Shaded: exploration decaying  |  500 = full episode"
if any(d[3] for d in data.values() if d):
    note += "  |  dotted line: continued training starts"
fig.text(0.99, 0.965 if nrow > 1 else 0.93, note, ha="right", fontsize=8.5, color=MUTED)
fig.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"Saved {OUT}")

# ---------- overlay: all models on one panel ----------
if not args.no_overlay:
    out2 = OUT[:-4] + "_overlay.png"
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.axvspan(0, args.explore_k, color="#f3f4f6", zorder=0)
    ax.text(args.explore_k / 2, 505, "exploration decaying", ha="center", va="top", fontsize=8.5, color=MUTED)
    starts = {round(d[3] / 5000) * 5000 for d in data.values() if d and d[3]}   # runs differ by a few steps
    for st in starts:
        ax.axvline(st / 1000, color=MUTED, lw=1, ls=":")
        ax.text(st / 1000 + 1, 505, "continued training", ha="left", va="top", fontsize=8.5, color=MUTED)
    ends = []
    for b in models:
        tr, ev, best, start = data[b]
        title, g = INFO.get(b, (b, "Aim 1"))
        ax.plot(tr.total_steps / 1000, tr.smooth, color=COL[g], lw=2, ls=DASH.get(b, "-"), label=title)
        ends.append([tr.smooth.iloc[-1], title, COL[g]])
    ends.sort(key=lambda z: z[0])                              # direct labels at the right end, de-overlapped
    pos = []
    for v, lab, c in ends:
        p = v if not pos else max(v, pos[-1] + 17)
        pos.append(p)
        ax.text(xmax * 1.025, p, lab, va="center", fontsize=8.5, color=INK)
        ax.plot([xmax * 1.003, xmax * 1.018], [v, p], color=c, lw=1)
    ax.set_xlim(0, xmax); ax.set_ylim(0, 510)
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel(f"Episode length during training\n({args.window}-episode average; 500 = full episode)")
    ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    ax.set_title(args.title or f"Learning curves (round '{args.tag}', seed {args.seed})", loc="left",
                 fontsize=13, fontweight="bold", color=INK, pad=12)
    fig.savefig(out2, dpi=200, bbox_inches="tight")
    print(f"Saved {out2}")
