"""One-slide summary of the simulation test: steps driven and distance from lane center, side by side.

  python plot_test_summary.py --tag g99 --starts 50
  python plot_test_summary.py --tag g99                     # 20 starts

Each panel: one dot per test start (seeds averaged per start), mean and bootstrap 95% CI per model,
the mean, and the p-value vs baseline (Wilcoxon signed-rank paired by start, Holm-corrected over the
7 comparisons with the baseline, separately for each measure). Saves runs/comparison_<tag>/test_summary[...].png
"""
import os, argparse
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"baseline": "Baseline (no APL)", "apl_topk": "+APL, top 10%", "apl_conn": "+APL, connectome",
         "apl_conn_ct": "+APL, connectome, per-class gain", "ln_apl_conn_ct": "+LN +APL connectome, per-class gain",
         "baseline_dopamine": "Dopamine, no APL", "apl_topk_dopamine": "Dopamine, +APL top 10%",
         "all_trainable_rs1": "All-trainable (non-bio)"}
GRP = {"baseline": "#8a919c", "apl_topk": "#257de0", "apl_conn": "#257de0", "apl_conn_ct": "#257de0",
       "ln_apl_conn_ct": "#257de0", "baseline_dopamine": "#f47230", "apl_topk_dopamine": "#f47230",
       "all_trainable_rs1": "#00b894"}                                   # validated palette (Baseline/Aim 1/2/3)
INK, MUTED, GRID = "#1f2430", "#5b6270", "#e6e8ec"
METRICS = [("steps", "A  Steps driven", "Steps driven per test start (max 500) — higher is better", "{:.0f}", 500.0),
           ("lane_dev", "B  Distance from lane center", "Distance from lane center (m) — lower is better", "{:.3f}", None)]

parser = argparse.ArgumentParser()
parser.add_argument("--tag", default="g99")
parser.add_argument("--starts", type=int, default=20)
parser.add_argument("--out", default=None)
args = parser.parse_args()
BASE = os.path.dirname(os.path.abspath(__file__))
CMP = os.path.join(BASE, "runs", f"comparison_{args.tag}")
SUF = f"_{args.starts}starts" if args.starts != 20 else ""
ep = pd.read_csv(os.path.join(CMP, f"test_episodes{SUF}.csv"))
ep["base"] = ep.model.str.replace(f"_{args.tag}", "", regex=False)
models = [m for m in NAMES if m in set(ep.base)]
rng = np.random.default_rng(0)


def holm(p):
    p = np.asarray(p); out, run = np.empty(len(p)), 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - i) * p[j])); out[j] = run
    return out


def fmt_p(p):
    s = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."
    return ("p < 0.001" if p < .001 else f"p = {p:.3f}" if p < .1 else f"p = {p:.2f}") + f" {s}"


plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#9aa1ab", "axes.labelcolor": "#2d3340",
                     "xtick.color": "#4a5160", "ytick.color": "#2d3340"})
fig, axs = plt.subplots(1, 2, figsize=(15, 6.6), sharey=True, gridspec_kw={"wspace": 0.42})
y = np.arange(len(models))[::-1]
for ax, (met, title, xlabel, fmt, cap) in zip(axs, METRICS):
    wide = ep[ep.base.isin(models)].groupby(["start", "base"])[met].mean().unstack()[models]
    xmax = cap if cap else float(np.nanmax(wide.values)) * 1.05
    others = [m for m in models if m != "baseline"]
    pb = dict(zip(others, holm([stats.wilcoxon((wide[m] - wide["baseline"]).values, zero_method="zsplit").pvalue
                                for m in others])))
    if cap:
        ax.axvline(cap, color=GRID, lw=1)
    for yi, m in zip(y, models):
        x = wide[m].dropna().values; c = GRP[m]
        ax.scatter(x, yi + rng.uniform(-0.18, 0.18, len(x)), s=12 if len(x) <= 30 else 8, color=c, alpha=.35, lw=0, zorder=2)
        i = rng.integers(0, len(x), (10000, len(x))); lo, hi = np.percentile(x[i].mean(1), [2.5, 97.5])
        ax.plot([lo, hi], [yi, yi], color=c, lw=3, solid_capstyle="round", zorder=3)
        ax.plot(x.mean(), yi, "o", ms=9, color=c, mec="white", mew=2, zorder=4)
        ax.text(xmax * 1.03, yi, fmt.format(x.mean()), va="center", fontsize=10, color=INK)
        if m in pb:
            sig = pb[m] < .05
            ax.text(xmax * 1.17, yi, fmt_p(pb[m]), va="center", fontsize=10, color=INK if sig else MUTED,
                    fontweight="bold" if sig else "normal")
    ax.text(xmax * 1.03, y[0] + 0.62, "mean", fontsize=9, color=MUTED, va="center")
    ax.text(xmax * 1.17, y[0] + 0.62, "vs baseline", fontsize=9, color=MUTED, va="center")
    ax.set_xlim(0, xmax * 1.08); ax.set_ylim(-0.6, len(models) - 0.15)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=14)
axs[0].set_yticks(y, [NAMES[m] for m in models])
n = ep.start.nunique()
fig.suptitle(f"Simulation test on {n} held-out starts (dots = starts, mean ± 95% CI)", x=0.01, ha="left",
             fontsize=14, fontweight="bold", color=INK, y=1.0)
fig.text(0.01, -0.03, "Seeds averaged per start. vs baseline: Wilcoxon signed-rank test paired by start, Holm-corrected "
         "over 7 comparisons per measure.  * p<.05  ** p<.01  *** p<.001", fontsize=9, color=MUTED)
out = args.out or os.path.join(CMP, f"test_summary{SUF}.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print(f"Saved {out}")
