"""Statistical comparison of steps driven on the test starts (output of evaluate_models.py).

  python evaluate_models.py --tag g99 --starts 50 --runs <runs...>     # 50 test starts (see README / chat)
  python compare_steps.py --tag g99 --starts 50

Design: every model drives the SAME test starts, so the comparison is paired by start.
For each model, steps are averaged over its seeds per start (one value per start), then
  1. Friedman test across all models (blocks = starts): do the models differ at all?
  2. Planned contrasts, one per question of the project, each a Wilcoxon signed-rank test on the per-start
     differences, with the mean difference + bootstrap 95% CI and the rank-biserial effect size (-1..1).
     p-values are Holm-corrected across all contrasts.
Caveat: the unit is the test start, so this asks whether THESE trained networks drive differently.
Whether an architecture reliably learns better is a question about seeds, which needs more seeds.
Saves runs/comparison_<tag>/steps_stats[_<N>starts].csv, steps_vs_baseline[...].csv and steps_driven[...].png
(steps per test start as dots, mean and 95% CI per model, p-value of each model vs baseline).
"""
import os, argparse
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--tag", default="g99")
parser.add_argument("--starts", type=int, default=20)
parser.add_argument("--ckpt", default="best")
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
CMP = os.path.join(BASE, "runs", f"comparison_{args.tag}")
SUFFIX = (f"_{args.starts}starts" if args.starts != 20 else "") + (f"_{args.ckpt}" if args.ckpt != "best" else "")
ep = pd.read_csv(os.path.join(CMP, f"test_episodes{SUFFIX}.csv"))
ep["base"] = ep.model.str.replace(f"_{args.tag}", "", regex=False)

NAMES = {"baseline": "Baseline (no APL)", "apl_topk": "+APL, top 10%", "apl_conn": "+APL, connectome",
         "apl_conn_ct": "+APL, connectome, per-class gain", "ln_apl_conn_ct": "+LN +APL connectome, per-class gain",
         "baseline_dopamine": "Dopamine, no APL", "apl_topk_dopamine": "Dopamine, +APL top 10%",
         "all_trainable_rs1": "All-trainable (non-bio)"}
CONTRASTS = [  # (aim, model, compared with, question)
    ("Aim 1", "apl_topk", "baseline", "APL top 10% vs no APL"),
    ("Aim 1", "apl_conn", "baseline", "APL connectome vs no APL"),
    ("Aim 1", "apl_conn_ct", "baseline", "APL connectome + per-class gain vs no APL"),
    ("Aim 1", "ln_apl_conn_ct", "baseline", "LN + APL connectome (per-class) vs no APL"),
    ("Aim 1", "apl_topk", "apl_conn", "top 10% rule vs connectome APL"),
    ("Aim 1", "apl_conn_ct", "apl_conn", "per-class gain vs one gain"),
    ("Aim 2", "baseline_dopamine", "baseline", "dopamine vs gradient, no APL"),
    ("Aim 2", "apl_topk_dopamine", "apl_topk", "dopamine vs gradient, APL top 10%"),
    ("Aim 3", "all_trainable_rs1", "apl_topk", "all-trainable vs best bio model"),
    ("Aim 3", "all_trainable_rs1", "baseline", "all-trainable vs baseline"),
]
models = [m for m in NAMES if m in set(ep.base)]
wide = ep[ep.base.isin(models)].groupby(["start", "base"]).steps.mean().unstack()[models]   # starts x models
seeds = ep.groupby("base").run.nunique()
rng = np.random.default_rng(0)


def boot_ci(x, n=10000):
    idx = rng.integers(0, len(x), (n, len(x)))
    return np.percentile(x[idx].mean(1), [2.5, 97.5])


print(f"Steps driven on {len(wide)} test starts (max 500), seeds averaged per start\n")
for m in models:
    x = wide[m].values
    lo, hi = boot_ci(x)
    fin = ep[ep.base == m].success.mean()
    print(f"  {NAMES[m]:38s} seeds {seeds[m]}  mean {x.mean():5.0f} [{lo:4.0f}, {hi:4.0f}]  median {np.median(x):5.0f}  finished {100 * fin:4.0f}%")

fr = stats.friedmanchisquare(*[wide[m].values for m in models])
print(f"\nFriedman test across {len(models)} models: chi2 = {fr.statistic:.1f}, p = {fr.pvalue:.2g}\n")

rows = []
for aim, a, b, q in CONTRASTS:
    if a not in wide or b not in wide:
        continue
    d = (wide[a] - wide[b]).values
    nz = d[d != 0]
    w = stats.wilcoxon(d, zero_method="zsplit")
    ranks = stats.rankdata(np.abs(nz))
    rbc = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum() if len(nz) else 0.0
    lo, hi = boot_ci(d)
    rows.append({"aim": aim, "question": q, "model": NAMES[a], "vs": NAMES[b], "starts": len(d),
                 "mean_diff": d.mean(), "ci_low": lo, "ci_high": hi, "median_diff": np.median(d),
                 "better_starts": int((d > 0).sum()), "worse_starts": int((d < 0).sum()),
                 "rank_biserial": rbc, "p": w.pvalue})
res = pd.DataFrame(rows)
order = np.argsort(res.p.values)
adj, running = np.empty(len(res)), 0.0
for i, j in enumerate(order):                       # Holm step-down
    running = max(running, min(1.0, (len(res) - i) * res.p.values[j]))
    adj[j] = running
res["p_holm"] = adj
res["significant"] = res.p_holm < 0.05
res.to_csv(os.path.join(CMP, f"steps_stats{SUFFIX}.csv"), index=False)

for _, r in res.iterrows():
    p = "p < 0.001" if r.p_holm < 0.001 else f"p = {r.p_holm:.3g}"
    print(f"  {r.aim}  {r.question:42s} {r.mean_diff:+5.0f} steps [{r.ci_low:+4.0f}, {r.ci_high:+4.0f}]  "
          f"better/worse on {r.better_starts}/{r.worse_starts} starts  r = {r.rank_biserial:+.2f}  {p}{'  *' if r.significant else ''}")
print(f"\nWilcoxon signed-rank, paired by start; p Holm-corrected over {len(res)} contrasts. "
      f"Saved {os.path.join(CMP, f'steps_stats{SUFFIX}.csv')}")

# ---------- each model vs baseline (for the figure): own family, Holm over these comparisons ----------
vb = [m for m in models if m != "baseline"] if "baseline" in models else []
pb = [stats.wilcoxon((wide[m] - wide["baseline"]).values, zero_method="zsplit").pvalue for m in vb]
order, pb_holm, running = np.argsort(pb), np.empty(len(pb)), 0.0
for i, j in enumerate(order):
    running = max(running, min(1.0, (len(pb) - i) * pb[j]))
    pb_holm[j] = running
P_BASE = dict(zip(vb, pb_holm))
pd.DataFrame({"model": [NAMES[m] for m in vb], "mean_diff_vs_baseline": [(wide[m] - wide["baseline"]).mean() for m in vb],
              "p": pb, "p_holm": pb_holm}).to_csv(os.path.join(CMP, f"steps_vs_baseline{SUFFIX}.csv"), index=False)


def fmt_p(p):
    stars = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."
    return ("p < 0.001" if p < .001 else f"p = {p:.3f}" if p < .1 else f"p = {p:.2f}") + f"  {stars}"


# ---------- figure: steps per start, mean and 95% CI per model, p vs baseline ----------
GRP = {"baseline": "Baseline", "apl_topk": "Aim 1", "apl_conn": "Aim 1", "apl_conn_ct": "Aim 1", "ln_apl_conn_ct": "Aim 1",
       "baseline_dopamine": "Aim 2", "apl_topk_dopamine": "Aim 2", "all_trainable_rs1": "Aim 3"}
COL = {"Baseline": "#8a919c", "Aim 1": "#257de0", "Aim 2": "#f47230", "Aim 3": "#00b894"}   # validated palette
INK, GRID = "#1f2430", "#e6e8ec"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#9aa1ab", "axes.labelcolor": "#2d3340",
                     "xtick.color": "#4a5160", "ytick.color": "#2d3340"})
fig, ax = plt.subplots(figsize=(9.2, 0.62 * len(models) + 1.4))
y = np.arange(len(models))[::-1]
ax.axvline(500, color=GRID, lw=1)
for yi, m in zip(y, models):
    x, c = wide[m].values, COL[GRP[m]]
    ax.scatter(x, yi + rng.uniform(-0.18, 0.18, len(x)), s=14 if len(x) <= 30 else 9, color=c, alpha=.35, lw=0, zorder=2)
    lo, hi = boot_ci(x)
    ax.plot([lo, hi], [yi, yi], color=c, lw=3, solid_capstyle="round", zorder=3)
    ax.plot(x.mean(), yi, "o", ms=9, color=c, mec="white", mew=2, zorder=4)
    ax.text(515, yi, f"{x.mean():.0f}", va="center", fontsize=9.5, color=INK)
    if m in P_BASE:
        ax.text(570, yi, fmt_p(P_BASE[m]), va="center", fontsize=9.5,
                color=INK if P_BASE[m] < .05 else "#5b6270", fontweight="bold" if P_BASE[m] < .05 else "normal")
ax.text(515, y[0] + 0.62, "mean", fontsize=9, color="#5b6270", va="center")
ax.text(570, y[0] + 0.62, "vs baseline", fontsize=9, color="#5b6270", va="center")
ax.set_yticks(y, [NAMES[m] for m in models])
ax.set_xlim(0, 545); ax.set_ylim(-0.6, len(models) - 0.2)
ax.set_xlabel("Steps driven per test start (max 500)")
ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0)
ax.set_title(f"Steps driven on {len(wide)} test starts (mean, 95% CI; dots = starts)", loc="left",
             fontsize=12, fontweight="bold", color=INK, pad=16)
ax.text(0, -0.16, f"vs baseline: Wilcoxon signed-rank test paired by start, Holm-corrected over {len(vb)} comparisons."
        "  * p<.05  ** p<.01  *** p<.001", transform=ax.transAxes, fontsize=8.5, color="#5b6270")
fig.savefig(os.path.join(CMP, f"steps_driven{SUFFIX}.png"), dpi=200, bbox_inches="tight")
print(f"Saved {os.path.join(CMP, f'steps_driven{SUFFIX}.png')}")
