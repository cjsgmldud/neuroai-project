"""Export a trained model for the Duckiebot, and check the exported copy behaves exactly like the original.

  python export_model.py --run baseline_s0               # uses checkpoints/best.pt
  python export_model.py --run apl_topk_s0 --ckpt final

Writes runs/<run>/export/:
  policy.npz      everything the model needs, for duckiebot/fly_policy.py (NumPy only, no PyTorch)
  policy.ts       TorchScript copy (backup, if PyTorch is available on the robot)
  config.json     the run's settings
Then compares NumPy vs PyTorch on 200 frames (ORN noise off): Q-values and chosen actions must match.
Copy policy.npz + the duckiebot/ folder to wherever the robot code runs.
"""
import os, sys, json, shutil, argparse
import numpy as np
import torch
from bio_net import build

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "duckiebot"))
from fly_policy import FlyPolicy  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--run", required=True)
parser.add_argument("--ckpt", default="best")
parser.add_argument("--frames", default=None, help="optional .npy of (N, 3, 40, 80) uint8 frames for the check")
args = parser.parse_args()

RUN = os.path.join(BASE, "runs", args.run)
OUT = os.path.join(RUN, "export")
os.makedirs(OUT, exist_ok=True)
cfg_all = json.load(open(os.path.join(RUN, "config.json")))
net = build(cfg_all["model"], torch.load(os.path.join(RUN, "checkpoints", f"{args.ckpt}.pt"), map_location="cpu")).eval()

# 1. NumPy file: every tensor of the state_dict + the model config
cfg = dict(net.cfg, n_kc=net.sizes["kc"], run=args.run, checkpoint=args.ckpt)
arrays = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
np.savez_compressed(os.path.join(OUT, "policy.npz"), __config__=json.dumps(cfg), **arrays)
shutil.copy(os.path.join(RUN, "config.json"), os.path.join(OUT, "config.json"))


# 2. TorchScript backup (noise off: deterministic)
class NoNoise(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x, noise=False)


try:
    ts = torch.jit.trace(NoNoise(net), torch.zeros(1, 3, 40, 80, dtype=torch.uint8), check_trace=False)
    ts.save(os.path.join(OUT, "policy.ts"))
    ts_ok = True
except Exception as e:                                       # not essential
    print(f"TorchScript export skipped: {e}")
    ts_ok = False

# 3. Check NumPy == PyTorch
if args.frames:
    frames = np.load(args.frames)[:200]
else:
    rng = np.random.default_rng(0)                           # smooth random images if no frames given
    frames = (rng.random((200, 3, 10, 20)).repeat(4, 2).repeat(4, 3) * 255).astype(np.uint8)
policy = FlyPolicy(os.path.join(OUT, "policy.npz"), noise=False)
with torch.no_grad():
    q_torch = net(torch.as_tensor(frames), noise=False).numpy()
q_np = np.stack([policy.q_values(f) for f in frames])
scale_q = np.abs(q_torch).max() + 1e-8
max_rel = np.abs(q_np - q_torch).max() / scale_q
agree = (q_np.argmax(1) == q_torch.argmax(1)).mean()
print(f"Exported {args.run} ({args.ckpt}) -> {OUT}")
print(f"  NumPy vs PyTorch: max difference {max_rel:.2e} of the Q range, same action on {100 * agree:.1f}% of frames")
if ts_ok:
    with torch.no_grad():
        q_ts = torch.jit.load(os.path.join(OUT, "policy.ts"))(torch.as_tensor(frames)).numpy()
    print(f"  TorchScript vs PyTorch: same action on {100 * (q_ts.argmax(1) == q_torch.argmax(1)).mean():.1f}% of frames")
if max_rel > 1e-3 or agree < 0.99:
    raise SystemExit("WARNING: the NumPy copy does not match the trained model. Do not use it on the robot.")

# 4. Copy into the repo's duckiebot/policies/ folder (tracked by git), so a teammate gets it with `git pull`
POL = os.path.join(BASE, "duckiebot", "policies")
os.makedirs(POL, exist_ok=True)
shutil.copy(os.path.join(OUT, "policy.npz"), os.path.join(POL, f"{args.run}.npz"))
info = {"run": args.run, "checkpoint": args.ckpt, "model": cfg_all.get("model"), "rule": cfg_all.get("rule", "gradient"),
        "gamma": cfg_all.get("gamma"), "reward_scale": cfg_all.get("reward_scale"),
        "export_check": {"max_q_difference": float(max_rel), "same_action_fraction": float(agree)}}
json.dump(info, open(os.path.join(POL, f"{args.run}.json"), "w"), indent=2)
print(f"  Copied to duckiebot/policies/{args.run}.npz -> commit and push it for the robot:")
print(f"    git add duckiebot/policies && git commit -m \"Policy {args.run}\" && git push")
