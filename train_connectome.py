import os, csv, time, random, argparse, logging
import numpy as np
import torch
import torch.nn.functional as F
from gym_duckietown.envs import DuckietownEnv
from connectome_net import ConnectomeQNet, preprocess
logging.getLogger("gym-duckietown").setLevel(logging.WARNING)

parser = argparse.ArgumentParser()
parser.add_argument("--shuffle", action="store_true", help="control: shuffled connectome")
parser.add_argument("--steps", type=int, default=150_000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--glom", choices=["sigmoid", "relu"], default="sigmoid")
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
run_name = ("shuffled" if args.shuffle else "connectome") + ("_relu" if args.glom == "relu" else "")
RUN = os.path.join(BASE, "runs", run_name)
CKPT = os.path.join(RUN, "checkpoints")
os.makedirs(CKPT, exist_ok=True)

# Task
SPEED = 0.2
STEERS = [-2.0, -1.0, 0.0, 1.0, 2.0]
MAX_LEN = 500
# DQN
GAMMA, BATCH, LR = 0.99, 64, 1e-4
BUFFER, LEARN_START = 50_000, 5_000
EPS_START, EPS_END, EPS_DECAY = 1.0, 0.05, 60_000
TARGET_EVERY = 2_000
# Evaluation and convergence
EVAL_EVERY, EVAL_EPISODES, EVAL_SEED = 50, 5, 999_000
CONVERGE_LEN, CONVERGE_STREAK = 0.95 * MAX_LEN, 3

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"


class LaneTask:
    def __init__(self, env):
        self.env = env

    def reset(self, seed):
        attempt = 0
        while True:
            self.env.seed(seed + 1000 * attempt)   # seeded start -> reproducible positions
            obs = self.env.reset()
            try:
                self.env.get_lane_pos2(self.env.cur_pos, self.env.cur_angle)
                break
            except Exception:
                attempt += 1                        # start not in a lane, try another
        self.t = 0
        return preprocess(obs)

    def step(self, a):
        obs, _, done, _ = self.env.step(np.array([SPEED, STEERS[a]]))
        self.t += 1
        try:
            lp = self.env.get_lane_pos2(self.env.cur_pos, self.env.cur_angle)
        except Exception:
            return preprocess(obs), -10.0, True, False          # left the lane
        if done:
            return preprocess(obs), -10.0, True, False          # went off-road
        reward = lp.dot_dir - 5 * abs(lp.dist)                  # lane position used for reward only
        return preprocess(obs), reward, False, self.t >= MAX_LEN


class Replay:
    def __init__(self, n, shape):
        self.s = np.zeros((n, *shape), np.uint8)
        self.s2 = np.zeros_like(self.s)
        self.a = np.zeros(n, np.int64)
        self.r = np.zeros(n, np.float32)
        self.d = np.zeros(n, np.float32)
        self.n, self.i, self.full = n, 0, False

    def add(self, s, a, r, s2, d):
        self.s[self.i], self.a[self.i], self.r[self.i] = s, a, r
        self.s2[self.i], self.d[self.i] = s2, d
        self.i = (self.i + 1) % self.n
        self.full = self.full or self.i == 0

    def sample(self, k):
        idx = np.random.randint(0, self.n if self.full else self.i, k)
        return [torch.as_tensor(x[idx], device=device)
                for x in (self.s, self.a, self.r, self.s2, self.d)]


env = DuckietownEnv(seed=args.seed, map_name="loop_empty", domain_rand=False,
                    camera_width=160, camera_height=120)
task = LaneTask(env)
q = ConnectomeQNet(shuffle=args.shuffle, seed=args.seed, glom_act=args.glom).to(device)
q_target = ConnectomeQNet(shuffle=args.shuffle, seed=args.seed, glom_act=args.glom).to(device)
q_target.load_state_dict(q.state_dict())
params = [p for p in q.parameters() if p.requires_grad]
opt = torch.optim.Adam(params, lr=LR)
buf = Replay(BUFFER, (3, 40, 80))


def act(s):
    with torch.no_grad():
        return int(q(torch.as_tensor(s[None], device=device)).argmax())


def update():
    S, A, R, S2, D = buf.sample(BATCH)
    with torch.no_grad():
        target = R + GAMMA * (1 - D) * q_target(S2).max(1).values
    pred = q(S).gather(1, A[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(pred, target)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 10.0)
    opt.step()
    return loss.item()


def evaluate():
    rewards, lengths = [], []
    for i in range(EVAL_EPISODES):
        s = task.reset(EVAL_SEED + i)                 # same 5 starts every evaluation
        total, n = 0.0, 0
        while True:
            s, r, term, trunc = task.step(act(s))
            total += r; n += 1
            if term or trunc:
                break
        rewards.append(total); lengths.append(n)
    return np.mean(rewards), np.std(rewards), np.mean(lengths), np.std(lengths)


train_file = open(os.path.join(RUN, "train_log.csv"), "w", newline="")
train_log = csv.writer(train_file)
train_log.writerow(["episode", "total_steps", "reward", "length", "epsilon", "mean_loss"])
eval_file = open(os.path.join(RUN, "eval_log.csv"), "w", newline="")
eval_log = csv.writer(eval_file)
eval_log.writerow(["episode", "total_steps", "reward_mean", "reward_sd", "length_mean", "length_sd"])

print(f"Run: {RUN} | device: {device} | shuffle: {args.shuffle} | steps: {args.steps:,}")
step, episode = 0, 0
streak, streak_start, converged_at = 0, None, None
ep_rewards, ep_lengths = [], []
t0 = time.time()

while step < args.steps:
    s = task.reset(args.seed * 100_000 + episode)
    total, n, losses = 0.0, 0, []
    while True:
        eps = max(EPS_END, EPS_START - step / EPS_DECAY * (EPS_START - EPS_END))
        a = random.randrange(len(STEERS)) if random.random() < eps else act(s)
        s2, r, term, trunc = task.step(a)
        buf.add(s, a, r, s2, float(term))
        s = s2; total += r; n += 1; step += 1
        if step >= LEARN_START:
            losses.append(update())
        if step % TARGET_EVERY == 0:
            q_target.load_state_dict(q.state_dict())
        if term or trunc:
            break

    episode += 1
    ep_rewards.append(total); ep_lengths.append(n)
    train_log.writerow([episode, step, round(total, 3), n, round(eps, 4),
                        round(float(np.mean(losses)), 5) if losses else ""])
    train_file.flush()

    if episode % 10 == 0:
        print(f"ep {episode:5d} | steps {step:7d} | eps {eps:.2f} | "
              f"reward {np.mean(ep_rewards[-10:]):7.1f} | length {np.mean(ep_lengths[-10:]):5.0f} | "
              f"{(time.time() - t0) / 60:5.1f} min", flush=True)

    if episode % EVAL_EVERY == 0:
        r_mean, r_sd, l_mean, l_sd = evaluate()
        eval_log.writerow([episode, step, round(r_mean, 3), round(r_sd, 3), round(l_mean, 1), round(l_sd, 1)])
        eval_file.flush()
        torch.save(q.state_dict(), os.path.join(CKPT, f"ep{episode:05d}.pt"))
        print(f"  EVAL ep {episode}: reward {r_mean:.1f} +/- {r_sd:.1f} | "
              f"length {l_mean:.0f} +/- {l_sd:.0f}", flush=True)
        if l_mean >= CONVERGE_LEN:
            streak += 1
            if streak == 1:
                streak_start = episode
            if streak >= CONVERGE_STREAK and converged_at is None:
                converged_at = streak_start
                print(f"  CONVERGED at episode {converged_at}", flush=True)
        else:
            streak = 0

torch.save(q.state_dict(), os.path.join(CKPT, "final.pt"))
with open(os.path.join(RUN, "summary.txt"), "w") as f:
    f.write(f"episodes: {episode}\nsteps: {step}\nconverged_at_episode: {converged_at}\n"
            f"minutes: {(time.time() - t0) / 60:.1f}\n")
print(f"Done: {episode} episodes, {step} steps, converged at episode {converged_at}")
train_file.close(); eval_file.close(); env.close()