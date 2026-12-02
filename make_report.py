"""Build runs/report.html: one self-contained page comparing every run in runs/.

Reads runs/<name>/train_log.csv, eval_log.csv and (if present) reevaluation.csv.
Open the file in a browser; plots are embedded, so it can also be sent as a single file.
"""
import os, io, glob, base64, argparse, html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="*", default=None, help="run folders (default: all in runs/)")
parser.add_argument("--window", type=int, default=25)
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")
MAX_LEN, THRESHOLD, STREAK = 500, 475, 3      # same criterion as train_connectome.py
COLORS = ["#2b6cb0", "#dd6b20", "#2f855a", "#9b2c2c", "#6b46c1", "#319795", "#b7791f", "#4a5568"]

names = args.runs or sorted(os.path.basename(os.path.dirname(p))
                            for p in glob.glob(os.path.join(RUNS, "*", "train_log.csv")))
if not names:
    raise SystemExit(f"No runs with train_log.csv found in {RUNS}")


def convergence_episode(ev):
    streak = 0
    for i, length in enumerate(ev.length_mean):
        streak = streak + 1 if length >= THRESHOLD else 0
        if streak == STREAK:
            return int(ev.episode.iloc[i - STREAK + 1])
    return None


def fig_to_img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


runs = {}
for name in names:
    d = os.path.join(RUNS, name)
    train = pd.read_csv(os.path.join(d, "train_log.csv"))
    ev_path = os.path.join(d, "eval_log.csv")
    ev = pd.read_csv(ev_path) if os.path.exists(ev_path) else pd.DataFrame()
    re_path = os.path.join(d, "reevaluation.csv")
    re = pd.read_csv(re_path) if os.path.exists(re_path) else None
    runs[name] = (train, ev, re)

# Summary table
rows = []
for name, (train, ev, re) in runs.items():
    has_ev = len(ev) > 0
    row = {
        "run": name,
        "episodes": int(train.episode.max()),
        "steps": int(train.total_steps.max()),
        "converged at episode": convergence_episode(ev) if has_ev else None,
        "best eval length": ev.length_mean.max() if has_ev else None,
        "last eval length": ev.length_mean.iloc[-1] if has_ev else None,
        "last lane deviation": ev.lane_dev_mean.iloc[-1] if has_ev and "lane_dev_mean" in ev else None,
        "last heading SD": ev.heading_sd.iloc[-1] if has_ev and "heading_sd" in ev else None,
    }
    if re is not None:
        best = re.sort_values(["success_rate", "length_mean"], ascending=False).iloc[0]
        row["re-eval best success"] = f"{100 * best.success_rate:.0f}% ({best.checkpoint})"
    rows.append(row)
table = pd.DataFrame(rows)


def fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.0f}"
    return html.escape(str(v))


table_html = "<table><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in table.columns) + "</tr>"
for _, r in table.iterrows():
    table_html += "<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in r.values) + "</tr>"
table_html += "</table>"

# Plots (one fixed color per run across all panels)
color = {n: COLORS[i % len(COLORS)] for i, n in enumerate(runs)}
figs = []
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for name, (train, ev, _) in runs.items():
    col = color[name]
    ax[0].plot(train.episode, train.length.rolling(args.window, min_periods=1).mean(), color=col, lw=1.8, label=name)
    ax[1].plot(train.episode, train.reward.rolling(args.window, min_periods=1).mean(), color=col, lw=1.8, label=name)
ax[0].axhline(THRESHOLD, ls="--", color="#c53030", lw=1)
ax[0].set(title=f"Training: episode length ({args.window}-episode avg)", xlabel="Episode", ylabel="Steps")
ax[1].set(title=f"Training: episode reward ({args.window}-episode avg)", xlabel="Episode", ylabel="Reward")
ax[0].legend(fontsize=8)
for a in ax: a.spines[["top", "right"]].set_visible(False)
figs.append(fig_to_img(fig))

if any(len(ev) for _, ev, _ in runs.values()):
    has_dev = any("lane_dev_mean" in ev for _, ev, _ in runs.values())
    fig, ax = plt.subplots(1, 3 if has_dev else 1, figsize=(15 if has_dev else 6, 4), squeeze=False)
    ax = ax[0]
    for name, (_, ev, _) in runs.items():
        col = color[name]
        if not len(ev):
            continue
        ax[0].errorbar(ev.episode, ev.length_mean, yerr=ev.length_sd, color=col, marker="o", ms=3,
                       capsize=2, lw=1, label=name)
        if has_dev and "lane_dev_mean" in ev:
            ax[1].plot(ev.episode, ev.lane_dev_mean, color=col, marker="o", ms=3, lw=1, label=name)
            ax[2].plot(ev.episode, ev.heading_sd, color=col, marker="o", ms=3, lw=1, label=name)
    ax[0].axhline(THRESHOLD, ls="--", color="#c53030", lw=1)
    ax[0].set(title="Evaluation: episode length (5 fixed starts)", xlabel="Episode", ylabel="Steps")
    if has_dev:
        ax[1].set(title="Evaluation: mean |distance from lane center|", xlabel="Episode", ylabel="Distance")
        ax[2].set(title="Evaluation: heading SD (rad)", xlabel="Episode", ylabel="SD")
    ax[0].legend(fontsize=8)
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    figs.append(fig_to_img(fig))

dopa = {n: t for n, (t, _, _) in runs.items() if "w_kc_mbon_change" in t}
if dopa:
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.5))
    for name, train in dopa.items():
        col = color[name]
        if train.delta_abs_mean.notna().any():
            ax[0].plot(train.episode, train.delta_abs_mean.rolling(args.window, min_periods=1).mean(), color=col, label=name)
        ax[1].plot(train.episode, 100 * train.w_kc_mbon_change, color=col, label=name)
        if "w_frac_zero" in train:
            ax[2].plot(train.episode, 100 * train.w_frac_zero, color=col, label=f"{name}: at 0")
            ax[2].plot(train.episode, 100 * train.w_frac_max, color=col, ls="--", label=f"{name}: at max")
    ax[0].set(title="Dopamine signal |δ| (per-episode mean)", xlabel="Episode")
    ax[1].set(title="KC→MBON weight change from start (%)", xlabel="Episode")
    ax[2].set(title="KC→MBON synapses at 0 / at max (%)", xlabel="Episode")
    ax[2].legend(fontsize=7)
    ax[0].legend(fontsize=8)
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    figs.append(fig_to_img(fig))

page = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Connectome training report</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; color: #1a202c; background: #fff; }}
table {{ border-collapse: collapse; margin: 12px 0 24px; font-size: 14px; }}
th, td {{ border: 1px solid #e2e8f0; padding: 6px 10px; text-align: right; }}
th {{ background: #f7fafc; }} td:first-child, th:first-child {{ text-align: left; }}
img {{ max-width: 100%; margin: 8px 0 20px; }}
</style></head><body>
<h1>Connectome lane-following: training report</h1>
<p>Converged = first of {STREAK} evaluations in a row with mean length ≥ {THRESHOLD} / {MAX_LEN}.</p>
{table_html}
{''.join(figs)}
</body></html>"""
out = os.path.join(RUNS, "report.html")
with open(out, "w") as f:
    f.write(page)
print(f"Saved {out} ({len(runs)} runs)")
