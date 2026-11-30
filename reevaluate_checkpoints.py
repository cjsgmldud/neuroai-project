import os, glob, argparse, logging
import numpy as np
import pandas as pd
import torch
from gym_duckietown.envs import DuckietownEnv
from connectome_net import ConnectomeQNet, preprocess
logging.getLogger("gym-duckietown").setLevel(logging.WARNING)

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", default=["connectome", "connectome_relu"])
parser.add_argument("--starts", type=int, default=20, help="number of test starting positions")
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
SPEED = 0.2
STEERS = [-2.0, -1.0, 0.0, 1.0, 2.0]
MAX_LEN = 500
TEST_SEED = 777_000      # new starts, different from the 5 used during training (999_000)
device = "cuda" if torch.cuda.is_available() else "cpu"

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


def run_episode(net, i):
    """Same rules as training: up to 500 steps, ends when the robot leaves the lane."""
    torch.manual_seed(i)                     # same ORN noise for every checkpoint
    obs = reset_to_start(TEST_SEED + i)
    total, n = 0.0, 0
    while n < MAX_LEN:
        with torch.no_grad():
            a = int(net(torch.as_tensor(preprocess(obs)[None], device=device)).argmax())
        obs, _, done, _ = env.step(np.array([SPEED, STEERS[a]]))
        n += 1
        try:
            lp = env.get_lane_pos2(env.cur_pos, env.cur_angle)
        except Exception:
            total -= 10.0
            break
        if done:
            total -= 10.0
            break
        total += lp.dot_dir - 5 * abs(lp.dist)
    return n, total


for run in args.runs:
    RUN = os.path.join(BASE, "runs", run)
    CKPT = os.path.join(RUN, "checkpoints")
    shuffle = run.startswith("shuffled")
    glom = "relu" if run.endswith("_relu") else "sigmoid"
    net = ConnectomeQNet(shuffle=shuffle, seed=0, glom_act=glom).to(device)
    net.eval()

    final_episode = int(pd.read_csv(os.path.join(RUN, "train_log.csv")).episode.max())
    paths = sorted(glob.glob(os.path.join(CKPT, "ep*.pt")))
    if os.path.exists(os.path.join(CKPT, "final.pt")):
        paths.append(os.path.join(CKPT, "final.pt"))

    print(f"\n=== {run} (shuffle: {shuffle}, glomerulus activation: {glom}) "
          f"| {len(paths)} checkpoints x {args.starts} starts ===", flush=True)
    summary, episodes = [], []
    for path in paths:
        name = os.path.basename(path)[:-3]
        ep = final_episode if name == "final" else int(name[2:])
        net.load_state_dict(torch.load(path, map_location=device))
        results = [run_episode(net, i) for i in range(args.starts)]
        L = np.array([r[0] for r in results], dtype=float)
        R = np.array([r[1] for r in results], dtype=float)
        summary.append({
            "checkpoint": name, "episode": ep,
            "success_rate": (L >= MAX_LEN).mean(),
            "length_mean": L.mean(), "length_sd": L.std(), "length_sem": L.std(ddof=1) / np.sqrt(len(L)),
            "reward_mean": R.mean(), "reward_sd": R.std(), "reward_sem": R.std(ddof=1) / np.sqrt(len(R)),
        })
        episodes += [{"checkpoint": name, "episode": ep, "start": i, "length": int(l), "reward": r}
                     for i, (l, r) in enumerate(results)]
        print(f"{name:>8} (ep {ep:4d}) | success {100 * (L >= MAX_LEN).mean():5.1f}% | "
              f"length {L.mean():5.0f} +/- {L.std(ddof=1) / np.sqrt(len(L)):4.0f} (SEM) | "
              f"reward {R.mean():6.1f}", flush=True)

    df = pd.DataFrame(summary)
    df.to_csv(os.path.join(RUN, "reevaluation.csv"), index=False)
    pd.DataFrame(episodes).to_csv(os.path.join(RUN, "reevaluation_episodes.csv"), index=False)
    best = df.sort_values(["success_rate", "length_mean"], ascending=False).iloc[0]
    print(f"BEST: {best.checkpoint} (episode {best.episode}) | success {100 * best.success_rate:.0f}% "
          f"| mean length {best.length_mean:.0f}")

env.close()