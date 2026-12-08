"""Example driving traces in the simulator, one panel per model (top view of the track).

  python plot_traces.py                          # the 8 robot models, round g99, seeds 0 and 1, test start 0
  python plot_traces.py --start 3                # another test start (same start for every model)
  python plot_traces.py --tag g99x --seeds 0 --ckpt final
  python plot_traces.py --replot                 # redraw from the saved traces CSV without driving again

Each model drives the same held-out test start (the starts used by evaluate_models.py) with its greedy
policy, once per seed. Panels are sorted by driving time (longest first); the title gives the mean time over
the seeds shown. Dot = start, arrow = driving direction, × = left the lane.
Saves runs/traces_<tag>_start<k>.png and .csv
"""
import os, json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SHARED = ["baseline", "apl_topk", "apl_conn", "apl_conn_ct", "ln_apl_conn_ct",
          "baseline_dopamine", "apl_topk_dopamine", "all_trainable_rs1"]
SEED_COL = ["#1f4e8c", "#e8833a", "#2a9d8f", "#8a5cc2"]       # seed 0, 1, 2, 3
ROAD, CENTER, INK, MUTED = "#8f98a6", "#e0a526", "#1f2430", "#5b6270"


def track_geometry(env):
    """Rounded rectangles for a loop map: outer edge, inner edge, yellow center line (x, z in meters)."""
    S = env.road_tile_size
    cells = [t["coords"] for t in env.grid if t is not None and t.get("drivable")]
    i = [c[0] for c in cells]; j = [c[1] for c in cells]
    x0, x1, z0, z1 = min(i) * S, (max(i) + 1) * S, min(j) * S, (max(j) + 1) * S
    return {"S": S, "outer": (x0, z0, x1 - x0, z1 - z0, S),
            "center": (x0 + S / 2, z0 + S / 2, x1 - x0 - S, z1 - z0 - S, S / 2),
            "inner": (x0 + S, z0 + S, x1 - x0 - 2 * S, z1 - z0 - 2 * S, 0.12 * S),
            "extent": (x0, x1, z0, z1)}


def draw_track(ax, g):
    for key, style in (("outer", dict(ec=ROAD, lw=1.3)), ("inner", dict(ec=ROAD, lw=1.3)),
                       ("center", dict(ec=CENTER, lw=1.4, ls=(0, (4, 3))))):
        x, z, w, h, r = g[key]
        ax.add_patch(FancyBboxPatch((x, z), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="none", zorder=1, **style))
    x0, x1, z0, z1 = g["extent"]; m = 0.12 * g["S"]
    ax.set_xlim(x0 - m, x1 + m); ax.set_ylim(z1 + m, z0 - m)          # z points down, as seen from above
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def plot(tr, meta, g, out, title):
    order = meta.groupby("model").seconds.mean().sort_values(ascending=False).index.tolist()
    ncol = min(4, len(order)); nrow = -(-len(order) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.75 * nrow + 0.5), squeeze=False)
    seeds = sorted(meta.seed.unique())
    for k, ax in enumerate(axs.ravel()):
        if k >= len(order):
            ax.axis("off"); continue
        m = order[k]
        draw_track(ax, g)
        for s in seeds:
            t = tr[(tr.model == m) & (tr.seed == s)]
            if t.empty:
                continue
            c = SEED_COL[s % len(SEED_COL)]
            ax.plot(t.x, t.z, color=c, lw=1.8, zorder=3, solid_capstyle="round")
            if not meta[(meta.model == m) & (meta.seed == s)].success.iloc[0]:
                ax.plot(t.x.iloc[-1], t.z.iloc[-1], "x", color=c, ms=7, mew=2.2, zorder=5)
        first = tr[tr.model == m].iloc[0]
        ax.plot(first.x, first.z, "o", color=INK, ms=4.5, zorder=6)
        th = meta[meta.model == m].angle0.iloc[0]                          # start heading -> arrow below the start
        dx, dz = np.cos(th), -np.sin(th)
        off = 0.22 * g["S"]
        ax.annotate("", (first.x + 0.3 * g["S"] * dx, first.z + off + 0.3 * g["S"] * dz), (first.x, first.z + off),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, mutation_scale=9), zorder=4)
        ax.set_title(f"{m} · {meta[meta.model == m].seconds.mean():.1f} s", loc="left", fontsize=10.5,
                     fontweight="bold", color=INK)
    handles = [plt.Line2D([], [], color=SEED_COL[s % len(SEED_COL)], lw=2, label=f"seed {s}") for s in seeds]
    handles += [plt.Line2D([], [], color=INK, marker="o", ls="", ms=5, label="start"),
                plt.Line2D([], [], color=MUTED, marker="x", ls="", ms=7, mew=2, label="left the lane")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="g99")
    parser.add_argument("--models", nargs="*", default=SHARED)
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    parser.add_argument("--start", type=int, default=0, help="test start index (as in evaluate_models.py)")
    parser.add_argument("--ckpt", default="best")
    parser.add_argument("--domain_rand", type=int, default=0)
    parser.add_argument("--replot", action="store_true", help="redraw from the saved CSV")
    args = parser.parse_args()

    BASE = os.path.dirname(os.path.abspath(__file__))
    RUNS = os.path.join(BASE, "runs")
    T = f"_{args.tag}" if args.tag != "none" else ""
    name = f"traces{T}_start{args.start}" + (f"_{args.ckpt}" if args.ckpt != "best" else "") + ("_dr" if args.domain_rand else "")
    csv, png = os.path.join(RUNS, name + ".csv"), os.path.join(RUNS, name + ".png")

    from common import make_env, LaneTask, TEST_SEED
    env = make_env(seed=0, domain_rand=args.domain_rand)
    g = track_geometry(env)
    dt = getattr(env, "delta_time", 1 / 30)                    # simulator time per step (s)

    if args.replot:
        tr = pd.read_csv(csv); meta = pd.read_csv(csv.replace(".csv", "_meta.csv"))
    else:
        import torch
        from bio_net import build
        task = LaneTask(env)
        rows, metas = [], []
        for m in args.models:
            for s in args.seeds:
                run_dir = os.path.join(RUNS, f"{m}{T}_s{s}")
                ck = os.path.join(run_dir, "checkpoints", f"{args.ckpt}.pt")
                if not os.path.exists(ck):
                    continue
                cfg = json.load(open(os.path.join(run_dir, "config.json")))
                net = build(cfg["model"], torch.load(ck, map_location="cpu")).eval()
                torch.manual_seed(args.start)                    # same ORN noise as in evaluate_models.py
                obs = task.reset(TEST_SEED + args.start)
                angle0 = float(env.cur_angle)
                xz, term, n = [(env.cur_pos[0], env.cur_pos[2])], False, 0
                while True:
                    with torch.no_grad():
                        a = int(net(torch.as_tensor(obs[None])).argmax())
                    obs, r, term, trunc, lp = task.step(a)
                    n += 1
                    xz.append((env.cur_pos[0], env.cur_pos[2]))
                    if term or trunc:
                        break
                rows += [(m, s, t, x, z) for t, (x, z) in enumerate(xz)]
                metas.append({"model": m, "seed": s, "steps": n, "seconds": n * dt, "success": not term, "angle0": angle0})
                print(f"{m:20s} seed {s}: {n:3d} steps ({n * dt:4.1f} s){'' if term else '  finished'}")
        if not rows:
            raise SystemExit("No runs found.")
        tr = pd.DataFrame(rows, columns=["model", "seed", "step", "x", "z"]); meta = pd.DataFrame(metas)
        tr.round(4).to_csv(csv, index=False); meta.to_csv(csv.replace(".csv", "_meta.csv"), index=False)
    plot(tr, meta, g, png, f"Example drives from test start {args.start} (round '{args.tag}', {args.ckpt} checkpoint)")
