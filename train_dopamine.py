"""Aim 2: KC -> MBON weights learned by a dopamine (three-factor) rule instead of gradients.

Same task, network, DQN settings, evaluation and convergence criterion as train_connectome.py.
What changes:
  - W_kc_mbon is frozen for the optimizer. It is changed only by the dopamine rule, once per
    environment step (online, like a real synapse), not from the replay buffer.
  - The CNN encoder and the readout are still trained by gradient (DQN loss), as in the baseline.

Dopamine rule (per step t, chosen action a):
  DAN signal (TD error)     delta = r + gamma * max_a' Q_target(s', a') - Q(s, a)    (clipped)
  Compartment signal        d_j   = delta * c_j
      --dan compartment:    c_j = dQ(s,a)/dMBON_j  (each MBON compartment gets a DAN signal
                                  signed by how that MBON drives the chosen action)
      --dan global:         c_j = 1                (one dopamine signal for all compartments)
  Eligibility trace         e_ij <- gamma * lambda * e_ij + KC_i * [MBON_j > 0] * c_j
  Weight change             dW_ij = eta * w_scale * delta * e_ij / max|e|
                            then W >= 0 and only on connectome synapses
  eta is relative: with delta = 1, the most eligible synapse changes by eta x (mean synapse weight).
  Note: with --dan compartment, e_ij * delta is the semi-gradient TD(lambda) step for this layer,
  computed from local factors only (pre KC, post MBON gate, compartment dopamine).
"""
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
parser.add_argument("--dan", choices=["compartment", "global"], default="compartment")
parser.add_argument("--eta", type=float, default=0.01, help="dopamine learning rate (relative)")
parser.add_argument("--lam", type=float, default=0.8, help="eligibility trace decay lambda")
parser.add_argument("--delta_clip", type=float, default=1.0)
parser.add_argument("--name", default=None, help="run folder name (default: built from options)")
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
run_name = args.name or ("dopamine_" + args.dan + ("_shuffled" if args.shuffle else "")
                         + ("_relu" if args.glom == "relu" else ""))
RUN = os.path.join(BASE, "runs", run_name)
CKPT = os.path.join(RUN, "checkpoints")
os.makedirs(CKPT, exist_ok=True)

# Task (same as train_connectome.py)
SPEED = 0.2
STEERS = [-2.0, -1.0, 0.0, 1.0, 2.0]
MAX_LEN = 500
# DQN (same as train_connectome.py)
GAMMA, BATCH, LR = 0.99, 64, 1e-4
BUFFER, LEARN_START = 50_000, 5_000
EPS_START, EPS_END, EPS_DECAY = 1.0, 0.05, 60_000
TARGET_EVERY = 2_000
# Evaluation and convergence (same as train_connectome.py)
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
            self.env.seed(seed + 1000 * attempt)
            obs = self.env.reset()
            try:
                self.env.get_lane_pos2(self.env.cur_pos, self.env.cur_angle)
                break
            except Exception:
                attempt += 1
        self.t = 0
        return preprocess(obs)

    def step(self, a):
        """Returns obs, reward, terminated, truncated, lane position (None if off the lane)."""
        obs, _, done, _ = self.env.step(np.array([SPEED, STEERS[a]]))
        self.t += 1
        try:
            lp = self.env.get_lane_pos2(self.env.cur_pos, self.env.cur_angle)
        except Exception:
            return preprocess(obs), -10.0, True, False, None
        if done:
            return preprocess(obs), -10.0, True, False, None
        reward = lp.dot_dir - 5 * abs(lp.dist)
        return preprocess(obs), reward, False, self.t >= MAX_LEN, lp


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


class DopamineRule:
    """Three-factor update of q.W_kc_mbon: presynaptic KC trace x postsynaptic gate x DAN signal."""

    def __init__(self, net):
        self.net = net
        self.trace = torch.zeros_like(net.W_kc_mbon)
        W = net.W_kc_mbon.detach()
        self.w_scale = W[net.mask_kc_mbon > 0].mean().item()   # mean synapse weight at start

    def credit(self, mbon, a):
        if args.dan == "global":
            return torch.ones_like(mbon[0])
        m = mbon.detach().clone().requires_grad_(True)
        (g,) = torch.autograd.grad(self.net.readout(m)[0, a], m)   # readout only, no parameter grads
        return g[0]

    def step(self, layers, a, q_sa, r, s2, term):
        kc, mbon = layers["kc"][0], layers["mbon"][0]
        c = self.credit(layers["mbon"], a) * (mbon > 0).float()
        self.trace.mul_(GAMMA * args.lam).add_(torch.outer(kc, c))
        with torch.no_grad():
            q_next = q_target(torch.as_tensor(s2[None], device=device)).max().item()
        delta = r + GAMMA * (1.0 - float(term)) * q_next - q_sa
        delta = float(np.clip(delta, -args.delta_clip, args.delta_clip))
        peak = self.trace.abs().max()
        if peak > 0:
            with torch.no_grad():
                W = self.net.W_kc_mbon
                W.add_(args.eta * self.w_scale * delta * self.trace / peak)
                W.mul_(self.net.mask_kc_mbon).clamp_(min=0.0)
        return delta

    def reset(self):
        self.trace.zero_()


env = DuckietownEnv(seed=args.seed, map_name="loop_empty", domain_rand=False,
                    camera_width=160, camera_height=120)
task = LaneTask(env)
q = ConnectomeQNet(shuffle=args.shuffle, seed=args.seed, glom_act=args.glom).to(device)
q_target = ConnectomeQNet(shuffle=args.shuffle, seed=args.seed, glom_act=args.glom).to(device)
q_target.load_state_dict(q.state_dict())
for net in (q, q_target):
    net.W_kc_mbon.requires_grad_(False)                  # KC -> MBON: dopamine rule only
params = [p for p in q.parameters() if p.requires_grad]  # CNN + readout
opt = torch.optim.Adam(params, lr=LR)
buf = Replay(BUFFER, (3, 40, 80))
dopamine = DopamineRule(q)
W_start = q.W_kc_mbon.detach().clone()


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


def act(s):
    with torch.no_grad():
        return int(q(torch.as_tensor(s[None], device=device)).argmax())


def evaluate():
    """Same 5 starts as train_connectome.py; also lane-center deviation and heading variability."""
    rewards, lengths, devs, heads = [], [], [], []
    for i in range(EVAL_EPISODES):
        s = task.reset(EVAL_SEED + i)
        total, n, dist, angle = 0.0, 0, [], []
        while True:
            s, r, term, trunc, lp = task.step(act(s))
            total += r; n += 1
            if lp is not None:
                dist.append(abs(lp.dist)); angle.append(lp.angle_rad)
            if term or trunc:
                break
        rewards.append(total); lengths.append(n)
        if dist:
            devs.append(np.mean(dist)); heads.append(np.std(angle))
    return (np.mean(rewards), np.std(rewards), np.mean(lengths), np.std(lengths),
            np.mean(devs) if devs else np.nan, np.mean(heads) if heads else np.nan)


train_file = open(os.path.join(RUN, "train_log.csv"), "w", newline="")
train_log = csv.writer(train_file)
train_log.writerow(["episode", "total_steps", "reward", "length", "epsilon", "mean_loss",
                    "delta_abs_mean", "w_kc_mbon_change"])
eval_file = open(os.path.join(RUN, "eval_log.csv"), "w", newline="")
eval_log = csv.writer(eval_file)
eval_log.writerow(["episode", "total_steps", "reward_mean", "reward_sd", "length_mean", "length_sd",
                   "lane_dev_mean", "heading_sd"])
with open(os.path.join(RUN, "config.txt"), "w") as f:
    f.write("\n".join(f"{k}: {v}" for k, v in vars(args).items()) + "\n")

print(f"Run: {RUN} | device: {device} | dan: {args.dan} | eta: {args.eta} | lambda: {args.lam} "
      f"| steps: {args.steps:,}")
step, episode = 0, 0
streak, streak_start, converged_at = 0, None, None
ep_rewards, ep_lengths = [], []
t0 = time.time()

while step < args.steps:
    s = task.reset(args.seed * 100_000 + episode)
    dopamine.reset()
    total, n, losses, deltas = 0.0, 0, [], []
    while True:
        eps = max(EPS_END, EPS_START - step / EPS_DECAY * (EPS_START - EPS_END))
        with torch.no_grad():
            qv, layers = q(torch.as_tensor(s[None], device=device), return_layers=True)
        a = random.randrange(len(STEERS)) if random.random() < eps else int(qv.argmax())
        s2, r, term, trunc, _ = task.step(a)
        buf.add(s, a, r, s2, float(term))
        if step >= LEARN_START:
            deltas.append(abs(dopamine.step(layers, a, qv[0, a].item(), r, s2, term)))
            losses.append(update())
        s = s2; total += r; n += 1; step += 1
        if step % TARGET_EVERY == 0:
            q_target.load_state_dict(q.state_dict())
        if term or trunc:
            break

    episode += 1
    ep_rewards.append(total); ep_lengths.append(n)
    w_change = ((q.W_kc_mbon - W_start).abs().sum() / W_start.abs().sum()).item()
    train_log.writerow([episode, step, round(total, 3), n, round(eps, 4),
                        round(float(np.mean(losses)), 5) if losses else "",
                        round(float(np.mean(deltas)), 5) if deltas else "", round(w_change, 5)])
    train_file.flush()

    if episode % 10 == 0:
        print(f"ep {episode:5d} | steps {step:7d} | eps {eps:.2f} | "
              f"reward {np.mean(ep_rewards[-10:]):7.1f} | length {np.mean(ep_lengths[-10:]):5.0f} | "
              f"|delta| {np.mean(deltas) if deltas else 0:.3f} | W change {100 * w_change:5.1f}% | "
              f"{(time.time() - t0) / 60:5.1f} min", flush=True)

    if episode % EVAL_EVERY == 0:
        r_mean, r_sd, l_mean, l_sd, dev, head = evaluate()
        eval_log.writerow([episode, step, round(r_mean, 3), round(r_sd, 3), round(l_mean, 1),
                           round(l_sd, 1), round(dev, 4), round(head, 4)])
        eval_file.flush()
        torch.save(q.state_dict(), os.path.join(CKPT, f"ep{episode:05d}.pt"))
        print(f"  EVAL ep {episode}: reward {r_mean:.1f} +/- {r_sd:.1f} | length {l_mean:.0f} +/- {l_sd:.0f} "
              f"| lane dev {dev:.3f} | heading SD {head:.3f}", flush=True)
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
