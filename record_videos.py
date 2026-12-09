"""Simulation videos of trained models driving one held-out test start.

  python record_videos.py                                   # apl_topk, baseline, baseline_dopamine, all_trainable_rs1
  python record_videos.py --start 3 --seed 1
  python record_videos.py --models apl_conn apl_conn_ct --tag g99x --ckpt final

Each model drives the same test start (the starts of evaluate_models.py, same ORN noise), so a video shows
exactly one of the test episodes. Per model: top view of the track with the robot camera in the corner,
model name, time, and the steering choice. Saves runs/videos/<run>_start<k>.mp4 and a 2x2 (or wider)
grid of all models side by side, time-aligned: runs/videos/grid_<tag>_s<seed>_start<k>.mp4.
The simulator runs at 30 steps per second, so the videos play in real time.
"""
import os, json, argparse, logging
import numpy as np
import torch
import cv2
import imageio
from common import make_env, LaneTask, TEST_SEED, MAX_LEN, STEERS
from bio_net import build

NAMES = {"baseline": "Baseline (no APL)", "apl_topk": "+APL, top 10%", "apl_conn": "+APL, connectome",
         "apl_conn_ct": "+APL, connectome, per-class gain", "ln_apl_conn_ct": "+LN +APL connectome, per-class",
         "baseline_dopamine": "Dopamine, no APL", "apl_topk_dopamine": "Dopamine, +APL top 10%",
         "all_trainable_rs1": "All-trainable (non-bio)"}
COLOR = {"baseline": (156, 145, 138), "apl_topk": (224, 125, 37), "apl_conn": (224, 125, 37),
         "apl_conn_ct": (224, 125, 37), "ln_apl_conn_ct": (224, 125, 37), "baseline_dopamine": (48, 114, 244),
         "apl_topk_dopamine": (48, 114, 244), "all_trainable_rs1": (148, 184, 0)}      # BGR, palette of the figures

parser = argparse.ArgumentParser()
parser.add_argument("--tag", default="g99")
parser.add_argument("--models", nargs="*", default=["apl_topk", "all_trainable_rs1", "baseline", "baseline_dopamine"])
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--start", type=int, default=3, help="test start index (as in evaluate_models.py)")
parser.add_argument("--ckpt", default="best")
parser.add_argument("--width", type=int, default=640, help="width of one model's panel (px)")
args = parser.parse_args()
logging.getLogger("gym-duckietown").setLevel(logging.WARNING)

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")
OUT = os.path.join(RUNS, "videos")
os.makedirs(OUT, exist_ok=True)
T = f"_{args.tag}" if args.tag != "none" else ""
W = args.width; H = W * 3 // 4
FPS = 30
env = make_env(seed=0)
task = LaneTask(env)
dt = getattr(env, "delta_time", 1 / FPS)


def top_view():
    img = env._render_img(800, 600, env.multi_fbo_human, env.final_fbo_human, env.img_array_human, top_down=True)
    return cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)


def text(img, s, xy, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def frame(m, t, a, status):
    img = top_view()
    cam = cv2.cvtColor(env.render_obs(), cv2.COLOR_RGB2BGR)                  # what the robot sees
    cw = W // 3; ch = cw * 3 // 4
    img[H - ch - 10:H - 10, W - cw - 10:W - 10] = cv2.resize(cam, (cw, ch))
    cv2.rectangle(img, (W - cw - 11, H - ch - 11), (W - 9, H - 9), (255, 255, 255), 1)
    text(img, "robot camera", (W - cw - 8, H - ch - 16), 0.45)
    cv2.rectangle(img, (0, 0), (W, 34), COLOR[m], -1)
    text(img, NAMES.get(m, m), (10, 24), 0.7, thick=2)
    text(img, f"{t * dt:5.1f} s", (W - 95, 24), 0.7, thick=2)
    # steering indicator: 5 boxes from hard left to hard right, the chosen one filled
    text(img, "L", (10, 58), 0.5)
    for k in range(len(STEERS)):
        x0 = 28 + k * 26
        cv2.rectangle(img, (x0, 44), (x0 + 22, 60), (255, 255, 255), -1 if k == a else 1)
    text(img, "R", (28 + 5 * 26 + 2, 58), 0.5)
    if status:
        text(img, status, (10, H - 20), 0.8, (80, 80, 255) if "left" in status else (120, 230, 120), 2)
    return img


videos = {}
for m in args.models:
    run = f"{m}{T}_s{args.seed}"
    run_dir = os.path.join(RUNS, run)
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    net = build(cfg["model"], torch.load(os.path.join(run_dir, "checkpoints", f"{args.ckpt}.pt"), map_location="cpu")).eval()
    # 1) drive without any extra rendering, exactly as in evaluate_models.py, and keep the actions
    torch.manual_seed(args.start)                                     # same ORN noise as evaluate_models.py
    s = task.reset(TEST_SEED + args.start)
    acts, term = [], False
    while True:
        with torch.no_grad():
            a = int(net(torch.as_tensor(s[None])).argmax())
        acts.append(a)
        s, r, term, trunc, lp = task.step(a)
        if term or trunc:
            break
    # 2) replay the same actions from the same start and render each step (rendering extra views can change
    #    later camera images slightly, so the video replays the test drive instead of driving again)
    task.reset(TEST_SEED + args.start)
    frames = [frame(m, 0, 2, "")]
    for t, a in enumerate(acts, 1):
        task.step(a)
        if t < len(acts):
            frames.append(frame(m, t, a, ""))
    t = len(acts)
    end = f"left the lane at {t * dt:.1f} s" if term else f"finished: {MAX_LEN} steps ({t * dt:.1f} s)"
    frames.append(frame(m, t, a, end))
    videos[m] = frames
    path = os.path.join(OUT, f"{run}_start{args.start}.mp4")
    imageio.mimwrite(path, [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames + [frames[-1]] * FPS], fps=FPS,
                     codec="libx264", quality=None, ffmpeg_params=["-preset", "veryfast", "-crf", "23"])
    print(f"{m:20s} {t:3d} steps  {end}  -> {path}")

# grid: all models side by side, time-aligned; a finished/failed model holds its last frame
n = len(videos); ncol = 2 if n <= 4 else 3; nrow = -(-n // ncol)
L = max(len(f) for f in videos.values()) + FPS
blank = np.full((H, W, 3), 255, np.uint8)
grid = []
for i in range(L):
    tiles = [videos[m][min(i, len(videos[m]) - 1)] for m in args.models] + [blank] * (ncol * nrow - n)
    rows = [np.hstack(tiles[r * ncol:(r + 1) * ncol]) for r in range(nrow)]
    grid.append(cv2.cvtColor(np.vstack(rows), cv2.COLOR_BGR2RGB))
gpath = os.path.join(OUT, f"grid{T}_s{args.seed}_start{args.start}.mp4")
imageio.mimwrite(gpath, grid, fps=FPS, codec="libx264", quality=None,
                 ffmpeg_params=["-preset", "veryfast", "-crf", "23"])
print(f"Grid -> {gpath}")
