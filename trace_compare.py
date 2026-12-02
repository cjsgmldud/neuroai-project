"""Trace comparison between models, in three parts:

  1. Setup        - internal architecture of each model (what is fixed / gradient / dopamine, inhibition)
  2. Performance  - actual driving traces on the map (all test starts), traces of one trial across
                    training (untrained -> early -> mid -> final), learning curves vs training steps
  3. Statistics   - success rate (accuracy), steps survived, lane-center deviation, heading SD,
                    with 95% CIs and paired tests against the baseline (same test starts)

Output: runs/<out>/index.html (open in a browser) plus the PNG figures and CSV data
(episodes.csv, traces.csv, progression.csv, stats.csv).

Models are given as "Label=run[,run2,...]"; several runs (different seeds) are pooled. Example:
  python trace_compare.py --models "Baseline=connectome" "+Dopamine=dopamine_compartment" \
                                   "+Dopamine (global)=dopamine_global" "Shuffled=shuffled"
Without --models, every run in DEFAULT_MODELS that exists is used.
"""
import os, io, glob, base64, argparse, logging, html, warnings
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy import stats
from gym_duckietown.envs import DuckietownEnv
from connectome_net import ConnectomeQNet, preprocess
from dopamine_net import DopamineQNet
logging.getLogger("gym-duckietown").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=RuntimeWarning)   # wilcoxon on tied/zero differences

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="*", default=None, help='"Label=run[,run...]"')
parser.add_argument("--starts", type=int, default=20, help="number of test starting positions")
parser.add_argument("--ckpt", choices=["final", "best"], default="final",
                    help="final.pt, or the checkpoint with the best evaluation length")
parser.add_argument("--trace_start", type=int, default=0, help="test start used for the training-progression traces")
parser.add_argument("--out", default="trace_comparison")
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")
OUT = os.path.join(RUNS, args.out)
os.makedirs(OUT, exist_ok=True)

SPEED = 0.2
STEERS = [-2.0, -1.0, 0.0, 1.0, 2.0]
MAX_LEN = 500
TEST_SEED = 777_000            # same test starts as reevaluate_checkpoints.py (not used in training)
CONVERGE_LEN, CONVERGE_STREAK = 475, 3
device = "cuda" if torch.cuda.is_available() else "cpu"

# Proposal models (slide 12) -> run folders. Missing folders are skipped.
DEFAULT_MODELS = [
    ("Baseline", ["connectome"]),
    ("+Inhibition", ["inhibition"]),
    ("+Dopamine", ["dopamine"]),
    ("Dopamine ctrl: gradient", ["dopamine_ctrl_gradient"]),
    ("+Both", ["both"]),
    ("All-trainable", ["all_trainable"]),
    ("Shuffled", ["shuffled"]),
]

# Internal architecture of each model, for the setup figure.
# Connection modes: "fixed" (connectome), "gradient", "dopamine". Edit when Aim 1 / Aim 3 models change.
BASE_ARCH = {"cnn": "gradient", "readout": "gradient", "orn_pn": "fixed", "pn_kc": "fixed", "kc_mbon": "gradient", "LN": False, "KC": "top-10%",
             "wiring": "hemibrain"}
ARCH = {
    "Baseline": {},
    "+Inhibition": {"LN": True, "KC": "APL feedback"},
    # Aim 2 models: frozen CNN (copied from the baseline), fixed opponent MBON readout
    "+Dopamine": {"cnn": "fixed", "readout": "fixed", "kc_mbon": "dopamine"},
    "Dopamine ctrl: gradient": {"cnn": "fixed", "readout": "fixed", "kc_mbon": "gradient"},
    "+Both": {"cnn": "fixed", "readout": "fixed", "LN": True, "KC": "APL feedback", "kc_mbon": "dopamine"},
    "All-trainable": {"orn_pn": "gradient", "pn_kc": "gradient", "wiring": "none (dense)"},
    "Shuffled": {"wiring": "shuffled"},
}


def build_net(run_dir):
    """Network for a run folder. Aim 1 / Aim 3 models with a different class: add a case here."""
    cfg = {}
    if os.path.exists(os.path.join(run_dir, "config.txt")):
        for line in open(os.path.join(run_dir, "config.txt")):
            if ":" in line:
                k, v = line.split(":", 1)
                cfg[k.strip()] = v.strip()
    name = os.path.basename(run_dir)
    shuffle = cfg.get("shuffle") == "True" or name.startswith("shuffled") or "_shuffled" in name
    glom = cfg.get("glom") or ("relu" if name.endswith("_relu") else "sigmoid")
    # connectome weights are buffers, so the checkpoint restores the (shuffled) wiring exactly
    seed = int(cfg.get("seed", 0))
    if cfg.get("model") == "dopamine_net":
        return DopamineQNet(kc_active=float(cfg.get("kc_active", 0.10)), shuffle=shuffle, seed=seed,
                            glom_act=glom, readout_seed=seed).to(device)
    return ConnectomeQNet(shuffle=shuffle, seed=seed, glom_act=glom).to(device)


def pick_checkpoint(run_dir, which):
    ckpt = os.path.join(run_dir, "checkpoints")
    if which == "best" and os.path.exists(os.path.join(run_dir, "eval_log.csv")):
        ev = pd.read_csv(os.path.join(run_dir, "eval_log.csv"))
        ev = ev[[os.path.exists(os.path.join(ckpt, f"ep{e:05d}.pt")) for e in ev.episode]]
        if len(ev):
            return os.path.join(ckpt, f"ep{int(ev.loc[ev.length_mean.idxmax(), 'episode']):05d}.pt")
    return os.path.join(ckpt, "final.pt")


def progression_checkpoints(run_dir):
    """Untrained, ~25%, ~50% of training, final."""
    eps = sorted(int(os.path.basename(p)[2:7]) for p in glob.glob(os.path.join(run_dir, "checkpoints", "ep*.pt")))
    out = [("untrained", None)]
    for frac in (0.25, 0.5):
        if eps:
            e = eps[min(len(eps) - 1, int(frac * len(eps)))]
            out.append((f"episode {e}", os.path.join(run_dir, "checkpoints", f"ep{e:05d}.pt")))
    out.append(("final", os.path.join(run_dir, "checkpoints", "final.pt")))
    return out


# ---------------------------------------------------------------- models
if args.models:
    models = []
    for m in args.models:
        label, runs = m.split("=", 1)
        models.append((label.strip(), [r.strip() for r in runs.split(",")]))
else:
    models = DEFAULT_MODELS
models = [(label, [r for r in runs if os.path.exists(os.path.join(RUNS, r, "checkpoints", "final.pt"))])
          for label, runs in models]
skipped = [label for label, runs in models if not runs]
models = [(label, runs) for label, runs in models if runs]
if skipped:
    print(f"Skipped (no runs/<name>/checkpoints/final.pt): {', '.join(skipped)}")
if not models:
    raise SystemExit("No trained runs found.")
labels = [label for label, _ in models]
BASELINE = labels[0]
COLORS = ["#2b6cb0", "#dd6b20", "#6b46c1", "#2f855a", "#9b2c2c", "#319795", "#b7791f", "#4a5568"]
color = {label: COLORS[i % len(COLORS)] for i, label in enumerate(labels)}
print("Models: " + " | ".join(f"{l} = {', '.join(r)}" for l, r in models))

# ---------------------------------------------------------------- simulator
env = DuckietownEnv(seed=0, map_name="loop_empty", domain_rand=False, camera_width=160, camera_height=120)


def reset_to_start(seed):
    attempt = 0
    while True:
        env.seed(seed + 1000 * attempt)
        obs = env.reset()
        try:
            env.get_lane_pos2(env.cur_pos, env.cur_angle)
            return obs
        except Exception:
            attempt += 1


def run_episode(net, i):
    """Drive from test start i with the greedy policy; same rules as training (500 steps, ends off-lane)."""
    torch.manual_seed(i)                     # same ORN noise for every model
    obs = reset_to_start(TEST_SEED + i)
    xz = [(env.cur_pos[0], env.cur_pos[2])]
    dist, angle, reward, outcome = [], [], 0.0, "success"
    for _ in range(MAX_LEN):
        with torch.no_grad():
            a = int(net(torch.as_tensor(preprocess(obs)[None], device=device)).argmax())
        obs, _, done, _ = env.step(np.array([SPEED, STEERS[a]]))
        xz.append((env.cur_pos[0], env.cur_pos[2]))
        try:
            lp = env.get_lane_pos2(env.cur_pos, env.cur_angle)
        except Exception:
            outcome = "left lane"; reward -= 10.0
            break
        if done:
            outcome = "off road"; reward -= 10.0
            break
        dist.append(lp.dist); angle.append(lp.angle_rad)
        reward += lp.dot_dir - 5 * abs(lp.dist)
    xz = np.array(xz)
    return {"xz": xz, "dist": dist, "angle": angle, "outcome": outcome,
            "success": outcome == "success", "steps": len(xz) - 1, "reward": reward,
            "lane_dev": np.mean(np.abs(dist)) if dist else np.nan,
            "heading_sd": np.std(angle) if len(angle) > 1 else np.nan,
            "path_length": float(np.linalg.norm(np.diff(xz, axis=0), axis=1).sum())}


def load(run_dir, ckpt):
    net = build_net(run_dir)
    if ckpt is not None:
        net.load_state_dict(torch.load(ckpt, map_location=device))
    net.eval()
    return net


# ---------------------------------------------------------------- drive
episodes, traces, progression, nets = [], [], [], {}
for label, runs in models:
    for run in runs:
        run_dir = os.path.join(RUNS, run)
        ckpt = pick_checkpoint(run_dir, args.ckpt)
        net = load(run_dir, ckpt)
        nets.setdefault(label, net)
        for i in range(args.starts):
            ep = run_episode(net, i)
            episodes.append({"model": label, "run": run, "checkpoint": os.path.basename(ckpt), "start": i,
                             **{k: ep[k] for k in ("success", "outcome", "steps", "reward", "lane_dev",
                                                   "heading_sd", "path_length")}})
            for t, (x, z) in enumerate(ep["xz"]):
                traces.append((label, run, i, t, x, z))
        ok = np.mean([e["success"] for e in episodes if e["run"] == run and e["model"] == label])
        print(f"{label:>18} | {run} ({os.path.basename(ckpt)}) | success {100 * ok:.0f}%", flush=True)
    run_dir = os.path.join(RUNS, runs[0])
    for stage, ckpt in progression_checkpoints(run_dir):
        ep = run_episode(load(run_dir, ckpt), args.trace_start)
        for t, (x, z) in enumerate(ep["xz"]):
            progression.append((label, stage, t, x, z, ep["outcome"]))

episodes = pd.DataFrame(episodes)
traces = pd.DataFrame(traces, columns=["model", "run", "start", "step", "x", "z"])
progression = pd.DataFrame(progression, columns=["model", "stage", "step", "x", "z", "outcome"])
episodes.to_csv(os.path.join(OUT, "episodes.csv"), index=False)
traces.round(4).to_csv(os.path.join(OUT, "traces.csv"), index=False)
progression.round(4).to_csv(os.path.join(OUT, "progression.csv"), index=False)

# ---------------------------------------------------------------- map
S = env.road_tile_size
tiles = [t for t in env.grid if t is not None]
lane_curves = []
for t in tiles:
    if t.get("drivable") and "curves" in t:
        for cps in t["curves"]:
            u = np.linspace(0, 1, 20)[:, None]
            p = (1 - u) ** 3 * cps[0] + 3 * u * (1 - u) ** 2 * cps[1] + 3 * u ** 2 * (1 - u) * cps[2] + u ** 3 * cps[3]
            lane_curves.append(p[:, [0, 2]])


def draw_map(ax):
    for t in tiles:
        i, j = t["coords"]
        ax.add_patch(Rectangle((i * S, j * S), S, S, fc="#b9bfc7" if t.get("drivable") else "#e3ecdc",
                               ec="white", lw=0.6, zorder=0))
    for c in lane_curves:
        ax.plot(c[:, 0], c[:, 1], color="white", lw=0.7, ls=(0, (3, 3)), zorder=1)
    ax.set_xlim(0, env.grid_width * S); ax.set_ylim(env.grid_height * S, 0)   # z points down, as in the top view
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_to_file(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=160, bbox_inches="tight"); plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}" alt="{name}">'


imgs = {}

# ---------------------------------------------------------------- 1. setup
MODE_COLOR = {"fixed": "#2b6cb0", "gradient": "#dd6b20", "dopamine": "#6b46c1"}
nodes = [("Camera", "3×40×80"), ("CNN", ""), ("Glom", "51"), ("ORN", "2,492"), ("PN", "111"),
         ("KC", "1,742"), ("MBON", "50"), ("Readout", "5 Q")]
fig, axes = plt.subplots(len(labels), 1, figsize=(12, 1.25 * len(labels) + 0.6), squeeze=False)
for ax, label in zip(axes[:, 0], labels):
    arch = {**BASE_ARCH, **ARCH.get(label, {})}
    edges = ["none", arch["cnn"], "fixed", arch["orn_pn"], arch["pn_kc"], arch["kc_mbon"], arch["readout"]]
    xs = np.arange(len(nodes)) * 1.5
    for k, (n, sub) in enumerate(nodes):
        fc = "#fdebd3" if n in ("CNN", "Readout") else ("#eef2f7" if n == "Camera" else "#dbe8f6")
        ax.add_patch(FancyBboxPatch((xs[k] - 0.55, -0.35), 1.1, 0.7, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec="#4a5568", lw=0.8))
        ax.text(xs[k], 0.08, n, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(xs[k], -0.17, arch["KC"] if n == "KC" else ("trained" if arch["cnn"] == "gradient" else "frozen") if n == "CNN"
                else ("fixed" if arch["readout"] == "fixed" else sub) if n == "Readout" else sub, ha="center", va="center", fontsize=7, color="#4a5568")
    for k, mode in enumerate(edges):
        if mode == "none":
            ax.annotate("", (xs[k + 1] - 0.57, 0), (xs[k] + 0.57, 0),
                        arrowprops=dict(arrowstyle="->", color="#a0aec0", ls=":", lw=1.2))
        else:
            ax.annotate("", (xs[k + 1] - 0.57, 0), (xs[k] + 0.57, 0),
                        arrowprops=dict(arrowstyle="-|>", color=MODE_COLOR[mode], lw=2.4 if mode != "fixed" else 1.6))
    if arch["LN"]:
        ax.text((xs[3] + xs[4]) / 2, 0.5, "LN ⊣", ha="center", fontsize=8, color="#c53030", fontweight="bold")
    if arch["KC"] == "APL feedback":
        ax.text(xs[5], 0.5, "APL ⊣", ha="center", fontsize=8, color="#c53030", fontweight="bold")
    net = nets[label]
    n_syn = int(net.mask_kc_mbon.sum()) if hasattr(net, "mask_kc_mbon") else 0   # KC -> MBON synapses
    count = lambda mod: sum(p.numel() for p in mod.parameters())
    n_grad = (count(net.cnn) if arch["cnn"] == "gradient" else 0) \
        + (count(net.readout) if arch["readout"] == "gradient" else 0) \
        + (n_syn if arch["kc_mbon"] == "gradient" else 0)
    n_dopa = n_syn if arch["kc_mbon"] == "dopamine" else 0
    info = f"wiring: {arch['wiring']}\ngradient params: {n_grad:,}" + (f"\ndopamine synapses: {n_dopa:,}" if n_dopa else "")
    ax.text(-1.0, 0, label, ha="right", va="center", fontsize=11, fontweight="bold", color=color[label])
    ax.text(xs[-1] + 0.8, 0, info, ha="left", va="center", fontsize=7.5, color="#4a5568")
    ax.set_xlim(-3.6, xs[-1] + 3.2); ax.set_ylim(-0.5, 0.75); ax.axis("off")
handles = [plt.Line2D([], [], color=c, lw=2.4, label=m) for m, c in MODE_COLOR.items()]
handles.append(plt.Line2D([], [], color="#c53030", marker="$⊣$", ls="", ms=9, label="inhibition"))
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
imgs["setup"] = fig_to_file(fig, "1_setup.png")

# ---------------------------------------------------------------- 2a. traces, all test starts
n = len(labels)
fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.9), squeeze=False)
for ax, label in zip(axes[0], labels):
    draw_map(ax)
    ep_m = episodes[episodes.model == label]
    tr_m = traces[traces.model == label]
    for (run, start), tr in tr_m.groupby(["run", "start"]):
        ok = bool(ep_m[(ep_m.run == run) & (ep_m.start == start)].success.iloc[0])
        ax.plot(tr.x, tr.z, color=color[label] if ok else "#c53030", lw=0.9, alpha=0.75, zorder=2)
        ax.plot(tr.x.iloc[0], tr.z.iloc[0], "o", color="black", ms=2.5, zorder=3)
        if not ok:
            ax.plot(tr.x.iloc[-1], tr.z.iloc[-1], "x", color="#c53030", ms=6, mew=1.8, zorder=4)
    ax.set_title(f"{label}\nsuccess {100 * ep_m.success.mean():.0f}%  ·  {len(ep_m)} trials", fontsize=10)
fig.suptitle(f"Driving traces from {args.starts} test starts ({args.ckpt} checkpoint).  "
             "Dot = start, red × = left the lane", fontsize=10, y=1.02)
imgs["traces"] = fig_to_file(fig, "2a_traces.png")

# ---------------------------------------------------------------- 2b. one trial across training
STAGE_COLORS = ["#a0aec0", "#f6ad55", "#4299e1", "#1a365d"]
fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.9), squeeze=False)
for ax, label in zip(axes[0], labels):
    draw_map(ax)
    pr = progression[progression.model == label]
    for (stage, tr), col in zip(pr.groupby("stage", sort=False), STAGE_COLORS):
        ax.plot(tr.x, tr.z, color=col, lw=1.6, zorder=2, label=f"{stage} ({len(tr) - 1} steps)")
        if tr.outcome.iloc[0] != "success":
            ax.plot(tr.x.iloc[-1], tr.z.iloc[-1], "x", color=col, ms=7, mew=2, zorder=4)
    first = pr.iloc[0]
    ax.plot(first.x, first.z, "o", color="black", ms=4, zorder=5)
    ax.set_title(label, fontsize=10)
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.32), frameon=False)
fig.suptitle(f"The same trial (test start {args.trace_start}) driven by checkpoints from across training",
             fontsize=10, y=1.02)
imgs["progression"] = fig_to_file(fig, "2b_progression.png")


# ---------------------------------------------------------------- 2c. training
def convergence(ev):
    streak = 0
    for k, length in enumerate(ev.length_mean):
        streak = streak + 1 if length >= CONVERGE_LEN else 0
        if streak == CONVERGE_STREAK:
            return int(ev.episode.iloc[k - CONVERGE_STREAK + 1]), int(ev.total_steps.iloc[k - CONVERGE_STREAK + 1])
    return None, None


conv_rows = []
fig, ax = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1]})
for label, runs in models:
    curves = []
    for run in runs:
        p = os.path.join(RUNS, run, "eval_log.csv")
        if not os.path.exists(p):
            continue
        ev = pd.read_csv(p)
        curves.append(ev)
        ce, cs = convergence(ev)
        conv_rows.append({"model": label, "run": run, "converged_episode": ce, "converged_steps": cs,
                          "trained_episodes": int(ev.episode.max()), "trained_steps": int(ev.total_steps.max())})
    if not curves:
        continue
    grid = np.linspace(0, min(c.total_steps.max() for c in curves), 100)
    Y = np.array([np.interp(grid, c.total_steps, c.length_mean) for c in curves])
    m = Y.mean(0)
    ax[0].plot(grid / 1000, m, color=color[label], lw=2, label=f"{label} (n={len(curves)})")
    if len(curves) > 1:
        sem = Y.std(0, ddof=1) / np.sqrt(len(curves))
        ax[0].fill_between(grid / 1000, m - sem, m + sem, color=color[label], alpha=0.2, lw=0)
ax[0].axhline(CONVERGE_LEN, ls="--", color="#c53030", lw=1)
ax[0].set(xlabel="Training steps (thousands)", ylabel="Evaluation episode length",
          title="Learning curves (mean ± SEM over runs)")
ax[0].legend(fontsize=8)
conv = pd.DataFrame(conv_rows)
for k, label in enumerate(labels):
    c = conv[conv.model == label] if len(conv) else conv
    for _, r in c.iterrows():
        y = r.converged_steps if r.converged_steps is not None and not pd.isna(r.converged_steps) else r.trained_steps
        done = r.converged_steps is not None and not pd.isna(r.converged_steps)
        ax[1].plot(y / 1000, k, "o" if done else ">", color=color[label], ms=8, mfc=color[label] if done else "white")
ax[1].set_yticks(range(len(labels))); ax[1].set_yticklabels(labels); ax[1].invert_yaxis()
ax[1].set(xlabel="Training steps to convergence (thousands)", title="Convergence (open ▷ = not converged)")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
imgs["training"] = fig_to_file(fig, "2c_training.png")
conv.to_csv(os.path.join(OUT, "convergence.csv"), index=False)

# ---------------------------------------------------------------- 3. statistics
METRICS = [("success", "Success rate (%)", 100, "higher"), ("steps", "Steps survived", 1, "higher"),
           ("lane_dev", "Lane-center deviation", 1, "lower"), ("heading_sd", "Heading SD (rad)", 1, "lower")]
per_start = episodes.groupby(["model", "start"])[[m for m, *_ in METRICS]].mean().reset_index()
rng = np.random.default_rng(0)


def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    boot = rng.choice(x, (5000, len(x))).mean(1)
    return x.mean(), *np.percentile(boot, [2.5, 97.5])


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


rows = []
for metric, name, scale, better in METRICS:
    base = per_start[per_start.model == BASELINE].set_index("start")[metric]
    for label in labels:
        ep_m = episodes[episodes.model == label]
        x = per_start[per_start.model == label].set_index("start")[metric]
        if metric == "success":
            mean = ep_m.success.mean(); lo, hi = wilson(int(ep_m.success.sum()), len(ep_m))
        else:
            mean, lo, hi = ci95(x.values)
        p, test = np.nan, ""
        if label != BASELINE:
            pair = pd.concat([base, x], axis=1, keys=["b", "m"]).dropna()
            if metric == "success" and ep_m.groupby("start").size().max() == 1 and \
                    episodes[episodes.model == BASELINE].groupby("start").size().max() == 1:
                b01 = int(((pair.b == 0) & (pair.m == 1)).sum()); b10 = int(((pair.b == 1) & (pair.m == 0)).sum())
                p = stats.binomtest(b01, b01 + b10).pvalue if b01 + b10 else 1.0
                test = "McNemar (exact)"
            elif len(pair) >= 2:
                try:
                    p = stats.wilcoxon(pair.m, pair.b).pvalue
                except ValueError:
                    p = 1.0
                test = "Wilcoxon signed-rank (paired by start)"
        rows.append({"metric": metric, "model": label, "mean": mean * scale, "ci_low": lo * scale,
                     "ci_high": hi * scale, "n": len(x.dropna()), "vs_baseline_diff":
                     (mean - (episodes[episodes.model == BASELINE].success.mean() if metric == "success"
                              else base.mean())) * scale if label != BASELINE else np.nan,
                     "test": test, "p": p})
st = pd.DataFrame(rows)
# Holm correction across models, within each metric
st["p_holm"] = np.nan
for metric in st.metric.unique():
    idx = st[(st.metric == metric) & st.p.notna()].sort_values("p").index
    m_ = len(idx); running = 0.0
    for r_, k in enumerate(idx):
        running = max(running, min(1.0, (m_ - r_) * st.loc[k, "p"]))
        st.loc[k, "p_holm"] = running
st.to_csv(os.path.join(OUT, "stats.csv"), index=False)


def stars(p):
    return "" if pd.isna(p) else "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 3.8))
for ax, (metric, name, scale, better) in zip(axes, METRICS):
    s = st[st.metric == metric].set_index("model").loc[labels]
    xk = np.arange(len(labels))
    ax.bar(xk, s["mean"], color=[color[l] for l in labels], alpha=0.85, width=0.65)
    ax.errorbar(xk, s["mean"], yerr=[s["mean"] - s.ci_low, s.ci_high - s["mean"]], fmt="none", ecolor="black",
                capsize=3, lw=1)
    if metric != "success":
        for k, label in enumerate(labels):
            v = per_start[per_start.model == label][metric].values
            ax.plot(k + rng.uniform(-0.18, 0.18, len(v)), v * scale, ".", color="black", ms=3, alpha=0.45)
    top = np.nanmax(np.r_[s.ci_high.values, per_start[metric].values * scale]) if metric != "success" else 100
    for k, label in enumerate(labels):
        if label != BASELINE:
            ax.text(k, top * 1.04, stars(s.loc[label, "p_holm"]), ha="center", fontsize=9)
    ax.set_ylim(0, top * 1.15)
    ax.set_xticks(xk); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_title(f"{name}\n({better} is better)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Test performance, {args.starts} new starts per run. Error bars: 95% CI "
             f"(Wilson for success, bootstrap otherwise). Stars: vs {BASELINE}, Holm-corrected", fontsize=9, y=1.03)
fig.tight_layout()
imgs["stats"] = fig_to_file(fig, "3_statistics.png")


# ---------------------------------------------------------------- HTML
def fmt(v, d=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (float, np.floating)):
        return f"{v:.{d}g}" if abs(v) < 1 else f"{v:.1f}"
    return html.escape(str(v))


tbl = "<table><tr><th>metric</th><th>model</th><th>mean [95% CI]</th><th>n</th><th>Δ vs baseline</th>" \
      "<th>test</th><th>p</th><th>p (Holm)</th></tr>"
for _, r in st.iterrows():
    tbl += (f"<tr><td>{r.metric}</td><td>{html.escape(r.model)}</td>"
            f"<td>{fmt(r['mean'])} [{fmt(r.ci_low)}, {fmt(r.ci_high)}]</td><td>{r.n}</td>"
            f"<td>{fmt(r.vs_baseline_diff)}</td><td>{r.test}</td><td>{fmt(r.p)}</td><td>{fmt(r.p_holm)} {stars(r.p_holm)}</td></tr>")
tbl += "</table>"

page = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Model trace comparison</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px auto; max-width: 1500px; padding: 0 16px; color: #1a202c; background: #fff; }}
h2 {{ margin-top: 36px; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; }}
p.note {{ color: #4a5568; font-size: 14px; max-width: 900px; }}
img {{ max-width: 100%; margin: 8px 0 16px; }}
table {{ border-collapse: collapse; font-size: 13px; }} th, td {{ border: 1px solid #e2e8f0; padding: 5px 9px; }}
th {{ background: #f7fafc; }} .wrap {{ overflow-x: auto; }}
</style></head><body>
<h1>Model trace comparison</h1>
<p class="note">Baseline: {html.escape(BASELINE)}. Test starts: {args.starts} new positions (seed {TEST_SEED}), not used
in training. Checkpoint: {args.ckpt}. Every model is driven from the same starts with the same ORN noise.</p>
<h2>1. Setup: internal architecture</h2>{imgs['setup']}
<h2>2. Performance</h2>
<h3>Driving traces</h3>{imgs['traces']}
<h3>One trial across training</h3>{imgs['progression']}
<h3>Training</h3>{imgs['training']}
<h2>3. Statistics</h2>{imgs['stats']}
<div class="wrap">{tbl}</div>
<p class="note">Lane deviation and heading SD are computed over the steps a trial stayed in the lane, so a model that
fails early is scored on fewer steps; read them together with success rate.</p>
</body></html>"""
with open(os.path.join(OUT, "index.html"), "w") as f:
    f.write(page)
print(f"Saved {os.path.join(OUT, 'index.html')}")
env.close()
