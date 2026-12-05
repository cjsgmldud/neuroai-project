"""Shared CNN encoder, trained once on a neutral task and then frozen in EVERY model.

Neutral task: predict the robot's lane position (distance from lane center, heading angle)
from the camera image. No steering, reward or connectome is involved, so the encoder does
not favor any of the compared circuits.

Architecture = the CNN of the connectome models: image -> 3 conv + linear -> 51 sigmoid
"glomerulus" outputs. A linear head on the 51 outputs predicts the lane pose; the head is
thrown away afterwards, only the CNN is kept.

Data: frames from a noisy rule-based driver (covers centered AND drifting poses), with the
simulator's domain randomization on (colors, lighting, camera noise) for transfer to the real
Duckiebot, plus brightness/contrast augmentation during training.

Usage:
  python pretrain_encoder.py                      # ~40k frames, writes runs/encoder/encoder.pt
  python pretrain_encoder.py --frames 5000 --epochs 2 --out runs/encoder_test   # quick test
"""
import os, json, time, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import make_env, lane_pos, preprocess, ENCODER_SEED, SPEED
from bio_net import make_cnn, N_GLOM

parser = argparse.ArgumentParser()
parser.add_argument("--frames", type=int, default=40_000)
parser.add_argument("--epochs", type=int, default=15)
parser.add_argument("--domain_rand", type=int, default=1, help="1 = simulator domain randomization on")
parser.add_argument("--out", default="runs/encoder")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = args.out if os.path.isabs(args.out) else os.path.join(BASE, args.out)
os.makedirs(OUT, exist_ok=True)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- 1. collect frames ----------
env = make_env(seed=args.seed, domain_rand=args.domain_rand)
X = np.zeros((args.frames, 3, 40, 80), np.uint8)
Y = np.zeros((args.frames, 2), np.float32)            # lane distance (m), heading angle (rad)
EP = np.zeros(args.frames, np.int32)                  # episode index, for a leak-free validation split
n, ep, t0 = 0, 0, time.time()
while n < args.frames:
    env.seed(ENCODER_SEED + ep)
    env.reset()
    if lane_pos(env) is None:
        ep += 1
        continue
    # Each episode gets its own driving style: gain, steering bias and noise level
    gain = np.random.uniform(3, 12)
    bias = np.random.normal(0, 0.6)
    noise = np.random.uniform(0.2, 1.5)
    for t in range(300):
        lp = lane_pos(env)
        if lp is None:
            break
        steer = gain * lp.dist + lp.angle_rad + bias + noise * np.random.randn()
        obs, _, done, _ = env.step(np.array([SPEED, np.clip(steer, -3, 3)]))
        lp = lane_pos(env)
        if lp is None or done:
            break
        X[n], Y[n], EP[n] = preprocess(obs), (lp.dist, lp.angle_rad), ep
        n += 1
        if n == args.frames:
            break
    ep += 1
    if ep % 20 == 0:
        print(f"collected {n:6d}/{args.frames} frames, {ep} episodes, {(time.time() - t0) / 60:.1f} min", flush=True)
env.close()
print(f"Collected {n} frames from {ep} episodes in {(time.time() - t0) / 60:.1f} min")

# ---------- 2. train ----------
mu, sd = Y.mean(0), Y.std(0) + 1e-8
Yn = (Y - mu) / sd
val = EP % 10 == 0                                    # every 10th episode held out
Xtr, Ytr = torch.as_tensor(X[~val]), torch.as_tensor(Yn[~val])
Xva, Yva = torch.as_tensor(X[val]), torch.as_tensor(Yn[val])

cnn = make_cnn().to(device)
head = nn.Linear(N_GLOM, 2).to(device)
opt = torch.optim.Adam(list(cnn.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)
best_score, best_state, r = -1e9, None, None


def augment(x):
    """Random brightness / contrast per image, for robustness to real-camera lighting."""
    x = x.float() / 255.0
    b = x.shape[0]
    contrast = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.6, 1.4)
    bright = torch.empty(b, 1, 1, 1, device=x.device).uniform_(-0.15, 0.15)
    mean = x.mean((1, 2, 3), keepdim=True)
    return ((x - mean) * contrast + mean + bright).clamp(0, 1) * 255.0


def r2(loader_x, loader_y):
    cnn.eval(); head.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(loader_x), 1024):
            preds.append(head(cnn(loader_x[i:i + 1024].to(device).float() / 255.0)).cpu())
    p = torch.cat(preds)
    ss_res = ((p - loader_y) ** 2).sum(0)
    ss_tot = ((loader_y - loader_y.mean(0)) ** 2).sum(0)
    cnn.train(); head.train()
    return (1 - ss_res / ss_tot).numpy()


for epoch in range(args.epochs):
    perm = torch.randperm(len(Xtr))
    losses = []
    for i in range(0, len(perm), 256):
        idx = perm[i:i + 256]
        x = augment(Xtr[idx].to(device)) / 255.0
        loss = F.mse_loss(head(cnn(x)), Ytr[idx].to(device))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    r_epoch = r2(Xva, Yva)
    if r_epoch.mean() > best_score:                     # keep the epoch that generalizes best
        best_score, r = r_epoch.mean(), r_epoch
        best_state = {k: v.detach().clone() for k, v in cnn.state_dict().items()}
    r_show = r_epoch
    print(f"epoch {epoch + 1:2d} | train loss {np.mean(losses):.4f} | val R2: distance {r_show[0]:.3f}, heading {r_show[1]:.3f}", flush=True)

cnn.load_state_dict(best_state)
cnn.eval()

# ---------- 3. save ----------
with torch.no_grad():
    g = torch.cat([cnn(Xva[i:i + 1024].to(device).float() / 255.0).cpu() for i in range(0, len(Xva), 1024)])
torch.save(cnn.state_dict(), os.path.join(OUT, "encoder.pt"))
meta = {"frames": int(n), "episodes": int(ep), "domain_rand": args.domain_rand, "epochs": args.epochs,
        "val_r2_distance": float(r[0]), "val_r2_heading": float(r[1]),
        "glomerulus_mean": float(g.mean()), "glomerulus_sd_across_frames": float(g.std(0).mean()),
        "glomeruli_nearly_constant": int((g.std(0) < 0.01).sum())}
with open(os.path.join(OUT, "encoder_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print(json.dumps(meta, indent=2))
print(f"Saved {os.path.join(OUT, 'encoder.pt')}")
