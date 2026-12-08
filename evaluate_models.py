"""Final test of every trained model on the SAME 20 held-out starting positions (never used in training).

  python evaluate_models.py                        # all runs made by train.py (folders with config.json)
  python evaluate_models.py --runs baseline_s0 apl_topk_s0 --ckpt final
  python evaluate_models.py --domain_rand 1        # test under randomized colors/lighting instead
  python evaluate_models.py --tag g99              # only runs named *_g99_s<seed>; results in runs/comparison_g99/
  python evaluate_models.py --tag none             # only runs WITHOUT a tag (the first round)

Per run:     runs/<run>/test_<ckpt>[_dr].csv     one row per test episode
Comparison:  runs/comparison/test_summary[_dr].csv   one row per model (seeds pooled), with 95% CIs
             runs/comparison/test_vs_baseline[_dr].csv  paired differences vs baseline on the same starts

Metrics (proposal slides): success = completes all 500 steps; steps survived; mean |distance| from lane
center (m); heading variability = SD of heading angle (rad); fraction of KCs active (sparsity);
steering smoothness (switch_rate = fraction of steps where the action changes, steer_change = mean |change|
in steering units); the full action sequence per episode (actions, one digit per step);
episodes to convergence (from training, eval_log.csv).
"""
import os, re, glob, json, argparse
import numpy as np
import pandas as pd
import torch
from common import make_env, LaneTask, TEST_SEED, MAX_LEN, STEERS
from bio_net import build

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="*", default=None)
parser.add_argument("--ckpt", default="best", help="best | final | ep00350 ...")
parser.add_argument("--starts", type=int, default=20)
parser.add_argument("--domain_rand", type=int, default=0)
parser.add_argument("--tag", default=None, help="only runs with this tag ('none' = untagged runs); default: all")
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")
OUT = os.path.join(RUNS, "comparison" + (f"_{args.tag}" if args.tag and args.tag != "none" else ""))
os.makedirs(OUT, exist_ok=True)
# Non-default settings get their own file names, so a 50-start test does not overwrite the 20-start one
SUFFIX = ("_dr" if args.domain_rand else "") + (f"_{args.starts}starts" if args.starts != 20 else "") \
         + (f"_{args.ckpt}" if args.ckpt != "best" else "")
device = "cuda" if torch.cuda.is_available() else "cpu"

runs = args.runs or sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(RUNS, "*", "config.json")))
UNTAGGED = {"baseline", "apl_topk", "apl_conn", "ln", "ln_apl_topk", "ln_apl_conn", "baseline_dopamine", "all_trainable",
            "apl_topk_dopamine", "all_trainable_rs01", "all_trainable_rs1", "apl_conn_ct", "ln_apl_conn_ct"}
if args.tag and not args.runs:
    labels = {r: re.sub(r"_s\d+$", "", r) for r in runs}
    if args.tag == "none":
        runs = [r for r in runs if labels[r] in UNTAGGED]
    else:
        runs = [r for r in runs if labels[r].endswith("_" + args.tag)]
if not runs:
    raise SystemExit("No runs with config.json found. Train models with train.py first.")


def model_label(run):
    return re.sub(r"_s\d+$", "", run)          # seeds of the same model are pooled


def convergence_episode(run_dir, threshold=0.95 * MAX_LEN, streak_needed=3):
    path = os.path.join(run_dir, "eval_log.csv")
    if not os.path.exists(path):
        return np.nan
    ev = pd.read_csv(path)
    streak = 0
    for i, length in enumerate(ev.length_mean):
        streak = streak + 1 if length >= threshold else 0
        if streak == streak_needed:
            return int(ev.episode.iloc[i - streak_needed + 1])
    return np.nan


env = make_env(seed=0, domain_rand=args.domain_rand)
task = LaneTask(env)
rows = []
for run in runs:
    run_dir = os.path.join(RUNS, run)
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    state = torch.load(os.path.join(run_dir, "checkpoints", f"{args.ckpt}.pt"), map_location="cpu")
    net = build(cfg["model"], state).to(device).eval()
    conv = convergence_episode(run_dir)
    episodes = []
    for i in range(args.starts):
        torch.manual_seed(i)                                   # same ORN noise for every model
        s = task.reset(TEST_SEED + i)
        n, total, dist, angle, kcf, acts = 0, 0.0, [], [], [], []
        while True:
            with torch.no_grad():
                qv, L = net(torch.as_tensor(s[None], device=device), return_layers=True)
            kcf.append((L["kc"] > 0).float().mean().item())
            a = int(qv.argmax()); acts.append(a)
            s, r, term, trunc, lp = task.step(a)
            n += 1; total += r
            if lp is not None:
                dist.append(abs(lp.dist)); angle.append(lp.angle_rad)
            if term or trunc:
                break
        episodes.append({"run": run, "model": model_label(run), "start": i, "steps": n,
                         "success": int(n >= MAX_LEN and not term), "reward": total,
                         "lane_dev": np.mean(dist) if dist else np.nan,
                         "heading_sd": np.std(angle) if len(angle) > 1 else np.nan,
                         "kc_frac_active": np.mean(kcf), "converged_episode": conv,
                         # steering smoothness: how often the action changes, and by how much (steering units)
                         "switch_rate": np.mean(np.diff(acts) != 0) if len(acts) > 1 else np.nan,
                         "steer_change": np.mean(np.abs(np.diff([STEERS[a] for a in acts]))) if len(acts) > 1 else np.nan,
                         "actions": "".join(map(str, acts))})
    df = pd.DataFrame(episodes)
    df.to_csv(os.path.join(run_dir, f"test{SUFFIX or '_best'}.csv"), index=False)
    rows.append(df)
    print(f"{run:28s} success {100 * df.success.mean():5.1f}% | steps {df.steps.mean():5.0f} | "
          f"lane dev {df.lane_dev.mean():.3f} m | heading SD {df.heading_sd.mean():.3f} | "
          f"KCs active {100 * df.kc_frac_active.mean():4.1f}% | action switches {100 * df.switch_rate.mean():4.1f}% | converged ep {conv}", flush=True)
env.close()

allep = pd.concat(rows)
allep.to_csv(os.path.join(OUT, f"test_episodes{SUFFIX}.csv"), index=False)


def ci95(x, n_boot=5000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, (n_boot, len(x))).mean(1)
    return x.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


summary = []
for model, g in allep.groupby("model", sort=False):
    row = {"model": model, "seeds": g.run.nunique(), "episodes": len(g)}
    for col in ["success", "steps", "lane_dev", "heading_sd", "switch_rate", "steer_change", "kc_frac_active"]:
        m, lo, hi = ci95(g[col])
        row.update({col: m, f"{col}_ci_low": lo, f"{col}_ci_high": hi})
    row["converged_episode_mean"] = g.drop_duplicates("run").converged_episode.mean()
    row["runs_converged"] = int(g.drop_duplicates("run").converged_episode.notna().sum())
    summary.append(row)
pd.DataFrame(summary).to_csv(os.path.join(OUT, f"test_summary{SUFFIX}.csv"), index=False)

# Paired comparison vs baseline: same seed number and same start -> difference per pair
BASE_LABEL = "baseline" + (f"_{args.tag}" if args.tag and args.tag != "none" else "")
if BASE_LABEL in allep.model.values:
    base = allep[allep.model == BASE_LABEL].copy()
    base["seed"] = base.run.str.extract(r"_s(\d+)$")[0]
    paired = []
    for model, g in allep[allep.model != BASE_LABEL].groupby("model", sort=False):
        g = g.copy()
        g["seed"] = g.run.str.extract(r"_s(\d+)$")[0]
        m = g.merge(base, on=["seed", "start"], suffixes=("", "_base"))
        row = {"model": model, "pairs": len(m)}
        for col in ["success", "steps", "lane_dev", "heading_sd", "switch_rate", "steer_change"]:
            d, lo, hi = ci95(m[col] - m[f"{col}_base"])
            row.update({f"{col}_diff": d, f"{col}_diff_ci_low": lo, f"{col}_diff_ci_high": hi,
                        f"{col}_diff_significant": bool(lo > 0 or hi < 0)})
        paired.append(row)
    pd.DataFrame(paired).to_csv(os.path.join(OUT, f"test_vs_baseline{SUFFIX}.csv"), index=False)

print(f"\nSaved {OUT}/test_summary{SUFFIX}.csv" + (f" and test_vs_baseline{SUFFIX}.csv" if BASE_LABEL in allep.model.values else ""))
