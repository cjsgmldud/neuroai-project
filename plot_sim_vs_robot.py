"""Simulation vs. real Duckiebot, side by side, ordered by the robot ranking.

  python plot_sim_vs_robot.py                      # sim: 20 test starts, seeds averaged per start
  python plot_sim_vs_robot.py --sim_seed 0         # sim: seed 0 only = the exact policies that ran on the robot
  python plot_sim_vs_robot.py --starts 50          # use the 50-start evaluation

Robot results: duckiebot/robot_results.csv, either one row per trial
    model,trial,seconds            (mean and SEM are computed)
or one row per model
    model,mean,sem,n
Model names as in the run folders: baseline, apl_topk, apl_conn, ... (without _g99_s0).
Simulation error bars: SEM over test starts. Saves runs/sim_vs_robot[...].png
"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"baseline": "Baseline (no APL)", "apl_topk": "+APL, top 10%", "apl_conn": "+APL, connectome",
         "apl_conn_ct": "+APL, connectome, per-class gain", "ln_apl_conn_ct": "+LN +APL connectome, per-class gain",
         "baseline_dopamine": "Dopamine, no APL", "apl_topk_dopamine": "Dopamine, +APL top 10%",
         "all_trainable_rs1": "All-trainable (non-bio)"}
GRP = {"baseline": "#8a919c", "apl_topk": "#257de0", "apl_conn": "#257de0", "apl_conn_ct": "#257de0",
       "ln_apl_conn_ct": "#257de0", "baseline_dopamine": "#f47230", "apl_topk_dopamine": "#f47230",
       "all_trainable_rs1": "#00b894"}
INK, MUTED, GRID = "#1f2430", "#5b6270", "#e6e8ec"

parser = argparse.ArgumentParser()
parser.add_argument("--tag", default="g99")
parser.add_argument("--starts", type=int, default=20)
parser.add_argument("--sim_seed", type=int, default=None, help="only this seed (default: average the seeds per start)")
parser.add_argument("--robot", default=None, help="robot CSV (default duckiebot/robot_results.csv)")
parser.add_argument("--out", default=None)
args = parser.parse_args()
BASE = os.path.dirname(os.path.abspath(__file__))
SUF = f"_{args.starts}starts" if args.starts != 20 else ""
ep = pd.read_csv(os.path.join(BASE, "runs", f"comparison_{args.tag}", f"test_episodes{SUF}.csv"))
ep["base"] = ep.model.str.replace(f"_{args.tag}", "", regex=False)
if args.sim_seed is not None:
    ep = ep[ep.run.str.endswith(f"_s{args.sim_seed}")]
per_start = ep.groupby(["base", "start"]).steps.mean()
sim = per_start.groupby("base").agg(mean="mean", sd="std", n="size")
sim["sem"] = sim.sd / np.sqrt(sim.n)

rb = pd.read_csv(args.robot or os.path.join(BASE, "duckiebot", "robot_results.csv"))
if "seconds" in rb:
    robot = rb.groupby("model").seconds.agg(mean="mean", sd="std", n="size")
    robot["sem"] = robot.sd / np.sqrt(robot.n)
else:
    robot = rb.set_index("model")[["mean", "sem", "n"]]
models = [m for m in robot.sort_values("mean", ascending=False).index if m in sim.index and m in NAMES]
sim_rank = sim.loc[models, "mean"].rank(ascending=False).astype(int)
rob_rank = robot.loc[models, "mean"].rank(ascending=False).astype(int)
n_rob = int(robot.n.max()) if robot.n.notna().any() else 0

plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#9aa1ab", "xtick.color": "#4a5160", "ytick.color": "#2d3340"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 0.52 * len(models) + 1.6), sharey=True, gridspec_kw={"wspace": 0.28})
y = np.arange(len(models))[::-1]
for ax, d, rank, fmt in ((a1, sim, sim_rank, "{:.0f}"), (a2, robot, rob_rank, "{:.1f} s")):
    m_ = d.loc[models, "mean"].values; e = d.loc[models, "sem"].values.astype(float)
    ax.barh(y, m_, height=0.62, color=[GRP[m] for m in models], zorder=2)
    ok = ~np.isnan(e)                                              # no bar where the SEM is unknown
    ax.errorbar(m_[ok], y[ok], xerr=e[ok], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
    xmax = np.nanmax(m_ + np.nan_to_num(e)) * 1.22
    for yi, v, ee in zip(y, m_, e):
        ax.text(v + np.nan_to_num(ee) + xmax * 0.015, yi, fmt.format(v), va="center", fontsize=9.5, color=INK)
    for yi, m in zip(y, models):
        ax.text(xmax * 1.03, yi, f"#{rank[m]}", va="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.text(xmax * 1.03, y[0] + 0.62, "rank", fontsize=8.5, color=MUTED, va="center")
    ax.set_xlim(0, xmax)
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0)
a1.set_yticks(y, [NAMES[m] for m in models]); a1.set_ylim(-0.6, len(models) - 0.15)
nsim = int(sim.n.max())
a1.set_xlabel("Steps"); a2.set_xlabel("Seconds")
a1.set_title(f"Simulation: steps on {nsim} test starts (mean ± SEM; max 500)"
             + (f", seed {args.sim_seed}" if args.sim_seed is not None else ""), loc="left", fontsize=10.5, color=INK)
a2.set_title(f"Real Duckiebot: time in lane (mean ± SEM, n = {n_rob})", loc="left", fontsize=10.5, color=INK)
fig.suptitle("Simulation vs. real robot, ordered by robot rank", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
rho = pd.Series(sim.loc[models, "mean"].values).corr(pd.Series(robot.loc[models, "mean"].values), method="spearman")
fig.text(0.01, -0.03, f"Simulation SEM over test starts{' (seeds averaged per start)' if args.sim_seed is None else ''}. "
         f"Rank agreement between simulation and robot: Spearman ρ = {rho:.2f} ({len(models)} models).",
         fontsize=8.5, color=MUTED)
out = args.out or os.path.join(BASE, "runs", f"sim_vs_robot{SUF}" + (f"_seed{args.sim_seed}" if args.sim_seed is not None else "") + ".png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print(sim.loc[models].round(1).to_string()); print(f"Spearman rho = {rho:.2f}\nSaved {out}")
