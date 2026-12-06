"""One-slide performance overview of a training round: test results (A) and learning curves (B).

  python plot_round_overview.py --tag g99                       # round 2 -> runs/comparison_g99/overview.png
  python plot_round_overview.py --tag g99x                      # after 50k more steps
  python plot_round_overview.py --tag g99 --title "Round 2: ..." --out my_figure.png

Needs evaluate_models.py --tag <tag> to have run first (reads runs/comparison_<tag>/). Models that were not
trained in this round are skipped. Seeds are pooled in panel A (as in test_summary.csv); panel B shows seed 0.
"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--tag", default="g99")
parser.add_argument("--title", default=None)
parser.add_argument("--out", default=None)
parser.add_argument("--pursuit_steps", type=float, default=454,
                    help="reference: pure-pursuit driver on the same 20 test starts (90%% success)")
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")
CMP = os.path.join(RUNS, f"comparison_{args.tag}" if args.tag != "none" else "comparison")
T = f"_{args.tag}" if args.tag != "none" else ""
OUT = args.out or os.path.join(CMP, "overview.png")

plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#9aa1ab", "axes.labelcolor": "#2d3340",
                     "xtick.color": "#4a5160", "ytick.color": "#2d3340"})
INK, MUTED, GRID = "#1f2430", "#5b6270", "#e6e8ec"
COL = {"Baseline": "#8a919c", "Aim 1": "#257de0", "Aim 2": "#f47230", "Aim 3": "#00b894"}   # validated palette
ROWS = [  # base name, label, group
    ("baseline", "Baseline (no APL)", "Baseline"),
    ("apl_topk", "+APL, top 10%", "Aim 1"),
    ("apl_conn", "+APL, connectome", "Aim 1"),
    ("apl_conn_ct", "+APL, connectome, per-class gain", "Aim 1"),
    ("ln", "+LN", "Aim 1"),
    ("ln_apl_topk", "+LN +APL top 10%", "Aim 1"),
    ("ln_apl_conn", "+LN +APL connectome", "Aim 1"),
    ("ln_apl_conn_ct", "+LN +APL connectome, per-class gain", "Aim 1"),
    ("baseline_dopamine", "Dopamine, dense KCs", "Aim 2"),
    ("apl_topk_dopamine", "Dopamine, +APL top 10%", "Aim 2"),
    ("all_trainable_rs1", "All-trainable, reward ×1", "Aim 3"),
    ("all_trainable_rs01", "All-trainable, reward ×0.1", "Aim 3"),
    ("all_trainable", "All-trainable, reward ×0.01", "Aim 3"),
]
KEY = [("baseline", "-"), ("apl_topk", "-"), ("apl_conn", (0, (4, 2))), ("apl_conn_ct", (0, (1.5, 1.5))),
       ("apl_topk_dopamine", "-"), ("all_trainable_rs1", "-")]
LABEL = {b: lab for b, lab, _ in ROWS}
GROUP = {b: g for b, _, g in ROWS}

s = pd.read_csv(os.path.join(CMP, "test_summary.csv")).set_index("model")
e = pd.read_csv(os.path.join(CMP, "test_episodes.csv"))
rows = [(b, lab, g) for b, lab, g in ROWS if b + T in s.index]
if not rows:
    raise SystemExit(f"No known models in {CMP}/test_summary.csv")

fig = plt.figure(figsize=(15, 0.62 * len(rows) + 1.0 if len(rows) > 9 else 6.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.42)

# ---------- A: test performance ----------
ax = fig.add_subplot(gs[0])
ys, y, prev = [], 0, None
for _, _, g in rows:
    if prev and g != prev:
        y += 0.6
    ys.append(y); y += 1; prev = g
ys = np.array(ys)
rng = np.random.default_rng(1)
if "baseline" + T in s.index:
    base = s.loc["baseline" + T, "steps"]
    ax.axvline(base, color=COL["Baseline"], ls="--", lw=1, zorder=1)
    ax.text(base, -1.05, "baseline", ha="center", va="bottom", fontsize=8.5, color=MUTED)
ax.axvline(args.pursuit_steps, color=INK, ls=":", lw=1.2, zorder=1)
ax.text(args.pursuit_steps - 6, -1.05, "pure pursuit\n(90% success)", ha="right", va="bottom", fontsize=8.5, color=MUTED)
ax.text(560, -1.05, "success", ha="right", va="bottom", fontsize=8.5, color=MUTED)
for yi, (b, lab, g) in zip(ys, rows):
    c, r = COL[g], s.loc[b + T]
    v = e[e.model == b + T].steps.values
    ax.scatter(v, yi + rng.uniform(-0.22, 0.22, len(v)), s=14, color=c, alpha=0.28, lw=0, zorder=2)
    ax.plot([r.steps_ci_low, r.steps_ci_high], [yi, yi], color=c, lw=2.2, solid_capstyle="round", zorder=3)
    ax.scatter(r.steps, yi, s=80, color=c, edgecolor="white", linewidth=2, zorder=4)
    ax.text(560, yi, f"{100 * r.success:.0f}%", va="center", ha="right", fontsize=10, color=INK,
            fontweight="bold" if r.success >= 0.4 else "normal")
ax.set_yticks(ys); ax.set_yticklabels([lab for _, lab, _ in rows], color=INK)
prev = None
for yi, (_, _, g) in zip(ys, rows):
    if g != prev:
        ax.text(-235, yi - 0.55, g, fontsize=9.5, fontweight="bold", color=MUTED if g == "Baseline" else COL[g],
                ha="left", va="center", clip_on=False)
        prev = g
ax.set_xlim(0, 565); ax.set_ylim(ys[-1] + 0.8, -1.3)
ax.set_xticks([0, 100, 200, 300, 400, 500])
seeds = int(s.seeds.max()) if "seeds" in s else 1
ax.set_xlabel(f"Steps survived on 20 held-out starts{' × ' + str(seeds) + ' seeds' if seeds > 1 else ''} "
              "(mean, 95% CI; dots = single episodes)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0)
ax.set_title("A   Test performance", loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=24, x=-0.47)

# ---------- B: learning curves (seed 0) ----------
ax2 = fig.add_subplot(gs[1])
ax2.axvspan(0, 60, color="#f3f4f6", zorder=0)
ax2.text(30, 470, "exploration\ndecaying", ha="center", va="top", fontsize=8.5, color=MUTED)
ends, xmax, start_marks = [], 150, set()
for b, ls in KEY:
    path = os.path.join(RUNS, f"{b}{T}_s0", "train_log.csv")
    if not os.path.exists(path):
        continue
    t = pd.read_csv(path)
    sm = t.length.rolling(50, min_periods=20).mean()
    ax2.plot(t.total_steps / 1000, sm, color=COL[GROUP[b]], lw=2, ls=ls, label=LABEL[b])
    ends.append([sm.iloc[-1], LABEL[b], COL[GROUP[b]]])
    xmax = max(xmax, t.total_steps.iloc[-1] / 1000)
    cfg_path = os.path.join(RUNS, f"{b}{T}_s0", "config.json")
    if os.path.exists(cfg_path):
        st = pd.read_json(cfg_path, typ="series").get("start_step", 0) or 0
        if st:
            start_marks.add(st / 1000)
for x in start_marks:
    ax2.axvline(x, color=MUTED, lw=1, ls=":")
    ax2.text(x + 1, 470, "continued\ntraining", ha="left", va="top", fontsize=8.5, color=MUTED)
ends.sort(key=lambda z: z[0])
pos = []
for val, lab, c in ends:                                   # direct labels, de-overlapped
    p = val if not pos else max(val, pos[-1] + 17)
    pos.append(p)
    ax2.text(xmax * 1.02, p, lab, va="center", fontsize=9, color=INK)
    ax2.plot([xmax * 1.003, xmax * 1.015], [val, p], color=c, lw=1)
ax2.set_xlim(0, xmax); ax2.set_ylim(0, 500)
ax2.set_xlabel("Training steps (thousands)")
ax2.set_ylabel("Episode length during training\n(50-episode average)")
ax2.grid(axis="y", color=GRID, lw=0.8); ax2.set_axisbelow(True)
ax2.spines[["top", "right"]].set_visible(False)
ax2.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.36, 1.0))
ax2.set_title("B   Learning curves (key models, seed 0)", loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=24)

fig.suptitle(args.title or f"Performance overview: round '{args.tag}'", fontsize=14, fontweight="bold", color=INK,
             x=0.02, ha="left", y=1.0)
fig.text(0.02, 0.005, f"{seeds} seed(s) per model. Reward ×0.01 for all biological models (fixed readout); "
         "all-trainable tested at ×0.01 / 0.1 / 1 (trained readout).", fontsize=8.5, color=MUTED, ha="left")
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"Saved {OUT}")
