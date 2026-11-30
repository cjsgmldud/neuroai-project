import os, glob, argparse, logging
import numpy as np
import pandas as pd
import torch
import imageio
import cv2
from gym_duckietown.envs import DuckietownEnv
from connectome_net import ConnectomeQNet, preprocess
logging.getLogger("gym-duckietown").setLevel(logging.WARNING)

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="connectome", help="folder name inside runs/")
parser.add_argument("--mid", type=int, default=None, help="episode number of the mid-training checkpoint")
parser.add_argument("--start", type=int, default=0, help="which evaluation starting position (0-4)")
parser.add_argument("--steps", type=int, default=500)
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(BASE, "runs", args.run)
CKPT = os.path.join(RUN, "checkpoints")
OUT = os.path.join(RUN, "videos")
os.makedirs(OUT, exist_ok=True)

SPEED = 0.2
STEERS = [-2.0, -1.0, 0.0, 1.0, 2.0]
EVAL_SEED = 999_000          # same starting positions as evaluation in train_connectome.py
SHUFFLE = args.run.startswith("shuffled")
GLOM = "relu" if args.run.endswith("_relu") else "sigmoid"
device = "cuda" if torch.cuda.is_available() else "cpu"

# Choose the mid-training checkpoint
episodes = sorted(int(os.path.basename(p)[2:7]) for p in glob.glob(os.path.join(CKPT, "ep*.pt")))
if args.mid is not None:
    mid_ep = args.mid
else:
    ev = pd.read_csv(os.path.join(RUN, "eval_log.csv"))
    ev = ev[ev.episode.isin(episodes)]
    mid_ep = int(ev.loc[(ev.length_mean - 250).abs().idxmin(), "episode"])   # halfway in performance
print(f"Mid-training checkpoint: episode {mid_ep}")


def load_net(checkpoint):
    torch.manual_seed(0)     # same initial weights as the training script
    net = ConnectomeQNet(shuffle=SHUFFLE, seed=0, glom_act=GLOM).to(device)
    if checkpoint is not None:
        net.load_state_dict(torch.load(checkpoint, map_location=device))
    net.eval()
    return net


stages = [
    ("pre", "Pre-training", None),
    ("mid", f"Mid-training (episode {mid_ep})", os.path.join(CKPT, f"ep{mid_ep:05d}.pt")),
    ("post", "Post-training (final)", os.path.join(CKPT, "final.pt")),
]

env = DuckietownEnv(seed=0, map_name="loop_empty", domain_rand=False,
                    camera_width=160, camera_height=120)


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


def camera_frame(obs):
    return cv2.resize(obs, (640, 480), interpolation=cv2.INTER_NEAREST)   # 4x, keeps pixels sharp


def chase_frame():
    return cv2.resize(env.render(mode="rgb_array"), (640, 480), interpolation=cv2.INTER_AREA)


def drive(net):
    torch.manual_seed(123)                       # same ORN noise sequence for every stage
    obs = reset_to_start(EVAL_SEED + args.start)
    cam, chase = [camera_frame(obs)], [chase_frame()]
    status = f"completed {args.steps} steps"
    for t in range(1, args.steps + 1):
        with torch.no_grad():
            a = int(net(torch.as_tensor(preprocess(obs)[None], device=device)).argmax())
        obs, _, done, _ = env.step(np.array([SPEED, STEERS[a]]))
        cam.append(camera_frame(obs)); chase.append(chase_frame())
        try:
            env.get_lane_pos2(env.cur_pos, env.cur_angle)
        except Exception:
            status = f"left lane at step {t}"
            break
        if done:
            status = f"went off road at step {t}"
            break
    return cam, chase, status


def put_text(img, text, y, scale=0.7, color=(255, 255, 255)):
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def labeled(frames, title, n_total):
    out = []
    for i in range(n_total):
        ended = i >= len(frames)
        img = np.ascontiguousarray(frames[min(i, len(frames) - 1)].copy())
        put_text(img, title, 30)
        put_text(img, f"step {min(i, len(frames) - 1)}", 60, 0.6)
        if ended:
            put_text(img, "LEFT LANE", 260, 1.4, (255, 80, 80))
        out.append(img)
    return out


results = {}
for tag, title, ckpt in stages:
    cam, chase, status = drive(load_net(ckpt))
    results[tag] = (title, cam, chase)
    imageio.mimsave(os.path.join(OUT, f"{tag}_camera.mp4"), cam, fps=30)
    imageio.mimsave(os.path.join(OUT, f"{tag}_chase.mp4"), chase, fps=30)
    print(f"{title}: {status}")

n = max(len(cam) for _, cam, _ in results.values())
for view, idx in [("camera", 1), ("chase", 2)]:
    panels = [labeled(results[tag][idx], results[tag][0], n) for tag, _, _ in stages]
    combined = [np.hstack(frames) for frames in zip(*panels)]
    imageio.mimsave(os.path.join(OUT, f"comparison_{view}.mp4"), combined, fps=30)
print(f"Saved videos to {OUT}")
env.close()