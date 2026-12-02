"""Aim 2: KC -> MBON learned by a dopamine rule (revised after the 12/1 feedback).

Model (dopamine_net.DopamineQNet): everything fixed except KC -> MBON.
  - CNN encoder: frozen, copied from a trained baseline run (--cnn), or random (--cnn random)
  - connectome ORN -> PN -> KC: fixed, KC sparsity top --kc_active
  - MBON -> action: FIXED opponent readout, one approach (M+) and one avoid (M-) MBON group per action

Dopamine rule (--rule dopamine), online, once per simulator step:
  DAN signal       delta = c*r + gamma * max_a' Q(s', a') - Q(s, a)             (clipped to +-1)
                   c = --reward_scale (0.1): per-step reward -> about [-0.15, 0.1], leaving the road -> -1,
                   so returns (~1 with gamma 0.9) fit the range of the fixed readout and delta is rarely clipped
  KC trace         e_a  <- exp(-dt / tau) * e_a ;  e_a += KC(s) for the chosen action a
                   (dt = one simulator step; tau in seconds, so the trace has a real time constant)
  Which DAN fires  delta > 0 (reward, PAM-like)      -> plasticity in the AVOID groups M-_a
                   delta < 0 (punishment, PPL1-like) -> plasticity in the APPROACH groups M+_a
  Plasticity in a targeted compartment (Berry et al. 2018; Cohn et al. 2015):
                   KC active with dopamine  -> depression   (LTD)
                   KC silent with dopamine  -> potentiation (LTP, small)
      dW_ij = -eta * w_ref * |delta| * (e_hat_ai - kappa * mean_k e_hat_ak)   j in the targeted group of action a
      e_hat = e / max(e)  (0 for actions not taken recently, so their compartments do not change)
  Result: a rewarded action loses "avoid" drive, a punished action loses "approach" drive.
  Depression alone (kappa = 0) drives every synapse toward 0. With kappa = 1 the potentiation of
  silent KCs exactly balances the depression of active KCs, so the total KC input to each
  compartment is conserved: learning redistributes weight toward/away from the active KCs
  instead of erasing it. Because synapses stop at 0, this balance is only approximate, so by
  default each MBON's total KC input is also rescaled to its starting value after every update
  (homeostatic synaptic scaling; --no_homeostasis turns it off). W is kept in [0, w_max].
  Ablation of the "weights converge to 0" problem: --kappa 0 --no_homeostasis

Control (--rule gradient): the SAME model and fixed readout, but KC -> MBON trained by DQN gradients
(replay buffer + target network). Comparing the two isolates the learning rule.
"""
import os, csv, math, time, random, argparse, logging
import numpy as np
import torch
import torch.nn.functional as F
from gym_duckietown.envs import DuckietownEnv
from connectome_net import preprocess
from dopamine_net import DopamineQNet
logging.getLogger("gym-duckietown").setLevel(logging.WARNING)

parser = argparse.ArgumentParser()
parser.add_argument("--rule", choices=["dopamine", "gradient"], default="dopamine")
parser.add_argument("--cnn", default="runs/connectome/checkpoints/final.pt",
                    help="checkpoint to copy the (frozen) CNN from, or 'random'")
parser.add_argument("--kc_active", type=float, default=0.10, help="fraction of KCs active (APL-like top-k)")
parser.add_argument("--eta", type=float, default=0.05, help="dopamine learning rate, relative to mean weight")
parser.add_argument("--kappa", type=float, default=1.0,
                    help="silent-KC potentiation: 1 = balances depression (weight conserved), 0 = depression only")
parser.add_argument("--tau", type=float, default=0.5, help="KC eligibility trace time constant (seconds)")
parser.add_argument("--no_homeostasis", action="store_true",
                    help="turn off per-MBON rescaling of total KC input (weights may drift / collapse)")
parser.add_argument("--gamma", type=float, default=0.9, help="discount (0 = predict immediate reward only)")
parser.add_argument("--delta_clip", type=float, default=1.0)
parser.add_argument("--reward_scale", type=float, default=0.1,
                    help="learning signal uses reward x this (logs keep the unscaled reward). 0.1 puts "
                         "returns in about [-1, 1], the range the fixed readout's Q values can reach")
parser.add_argument("--w_max", type=float, default=5.0, help="max synapse weight, x mean initial weight")
parser.add_argument("--shuffle", action="store_true", help="control: shuffled connectome")
parser.add_argument("--steps", type=int, default=150_000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--glom", choices=["sigmoid", "relu"], default="sigmoid")
parser.add_argument("--name", default=None, help="run folder name (default: built from options)")
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
run_name = args.name or ("dopamine" if args.rule == "dopamine" else "dopamine_ctrl_gradient") \
    + (f"_kc{round(100 * args.kc_active)}" if args.kc_active != 0.10 else "") \
    + ("_shuffled" if args.shuffle else "") + ("_relu" if args.glom == "relu" else "") \
    + ("_randcnn" if args.cnn == "random" else "") + (f"_s{args.seed}" if args.seed else "")
RUN = os.path.join(BASE, "runs", run_name)
CKPT = os.path.join(RUN, "checkpoints")
os.makedirs(CKPT, exist_ok=True)

# Task (same as train_connectome.py)
SPEED = 0.2
STEERS = [-2.0, -1.0, 0.0, 1.0, 2.0]
MAX_LEN = 500
# Exploration, evaluation and convergence (same as train_connectome.py)
EPS_START, EPS_END, EPS_DECAY = 1.0, 0.05, 60_000
EVAL_EVERY, EVAL_EPISODES, EVAL_SEED = 50, 5, 999_000
CONVERGE_LEN, CONVERGE_STREAK = 0.95 * MAX_LEN, 3
# Gradient control only (same DQN settings as train_connectome.py)
BATCH, LR, BUFFER, LEARN_START, TARGET_EVERY = 64, 1e-4, 50_000, 5_000, 2_000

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


def make_net():
    return DopamineQNet(n_actions=len(STEERS), kc_active=args.kc_active, shuffle=args.shuffle, seed=args.seed,
                        glom_act=args.glom, readout_seed=args.seed,
                        train_kc_mbon_by_gradient=args.rule == "gradient").to(device)


env = DuckietownEnv(seed=args.seed, map_name="loop_empty", domain_rand=False,
                    camera_width=160, camera_height=120)
DT = getattr(env, "delta_time", 1 / 30)          # seconds per simulator step
TRACE_DECAY = math.exp(-DT / args.tau)
task = LaneTask(env)
q = make_net()

# Frozen CNN: copy from a trained baseline run
if args.cnn != "random":
    path = args.cnn if os.path.isabs(args.cnn) else os.path.join(BASE, args.cnn)
    if not os.path.exists(path):
        raise SystemExit(f"CNN checkpoint not found: {path}\nTrain the baseline first "
                         f"(python train_connectome.py) or use --cnn random")
    state = torch.load(path, map_location=device)
    q.cnn.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("cnn.")})

# Readout gain: average MBON activity x gain = 1, measured on random-action driving
with torch.no_grad():
    CAL_SEED = 500_000 + 1_000 * args.seed            # separate from training/eval/test starts
    acts, s = [], task.reset(CAL_SEED)
    for _ in range(300):
        _, L = q(torch.as_tensor(s[None], device=device), return_layers=True)
        acts.append(L["mbon"].mean().item())
        s, _, term, trunc, _ = task.step(random.randrange(len(STEERS)))
        if term or trunc:
            s = task.reset(CAL_SEED + len(acts))
    q.readout.gain.fill_(1.0 / max(np.mean(acts), 1e-8))

W_start = q.W_kc_mbon.detach().clone()
MASK = q.mask_kc_mbon
W_REF = W_start[MASK > 0].mean().item()
W_MAX = args.w_max * W_REF
COL_TOTAL = W_start.sum(0)                         # starting total KC input of each MBON


def constrain(W):
    """Connectome synapses only, 0 <= w <= w_max, and (default) each MBON's total input kept constant."""
    W.mul_(MASK).clamp_(0.0, W_MAX)
    if not args.no_homeostasis:
        W.mul_(COL_TOTAL / W.sum(0).clamp_min(1e-12))
        W.clamp_(max=W_MAX)


class DopamineRule:
    def __init__(self):
        self.e = torch.zeros(len(STEERS), W_start.shape[0], device=device)   # KC trace per action

    def reset(self):
        self.e.zero_()

    def step(self, kc, a, q_sa, r, q_next, term):
        self.e.mul_(TRACE_DECAY)
        self.e[a] += kc
        delta = r + args.gamma * (1.0 - float(term)) * q_next - q_sa
        delta = float(np.clip(delta, -args.delta_clip, args.delta_clip))
        peak = self.e.max()
        if peak <= 0 or delta == 0:
            return delta
        e_hat = self.e / peak                                        # (actions, KCs), 0..1
        plast = e_hat - args.kappa * e_hat.mean(1, keepdim=True)     # >0: LTD (active KC), <0: LTP (silent KC)
        target = q.readout.minus if delta > 0 else q.readout.plus    # (actions, MBONs)
        with torch.no_grad():
            W = q.W_kc_mbon
            W.add_(-args.eta * W_REF * abs(delta) * plast.T @ target)
            constrain(W)
        return delta


rule = DopamineRule()
if args.rule == "gradient":
    q_target = make_net()
    q_target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam([q.W_kc_mbon], lr=LR)
    buf = Replay(BUFFER, (3, 40, 80))


def update_gradient():
    S, A, R, S2, D = buf.sample(BATCH)
    with torch.no_grad():
        target = R + args.gamma * (1 - D) * q_target(S2).max(1).values
    pred = q(S).gather(1, A[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(pred, target)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([q.W_kc_mbon], 10.0)
    opt.step()
    with torch.no_grad():
        constrain(q.W_kc_mbon)                      # same constraints as the dopamine rule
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


def weight_stats():
    W = q.W_kc_mbon.detach()[MASK > 0]
    return W.mean().item() / W_REF, (W <= 0).float().mean().item(), (W >= W_MAX).float().mean().item()


train_file = open(os.path.join(RUN, "train_log.csv"), "w", newline="")
train_log = csv.writer(train_file)
train_log.writerow(["episode", "total_steps", "reward", "length", "epsilon", "mean_loss",
                    "delta_abs_mean", "delta_clip_frac", "w_kc_mbon_change", "w_mean_ratio", "w_frac_zero", "w_frac_max"])
eval_file = open(os.path.join(RUN, "eval_log.csv"), "w", newline="")
eval_log = csv.writer(eval_file)
eval_log.writerow(["episode", "total_steps", "reward_mean", "reward_sd", "length_mean", "length_sd",
                   "lane_dev_mean", "heading_sd"])
with open(os.path.join(RUN, "config.txt"), "w") as f:
    f.write("model: dopamine_net\n" + "\n".join(f"{k}: {v}" for k, v in vars(args).items())
            + f"\ndt: {DT}\ntrace_decay: {TRACE_DECAY}\nreadout_gain: {q.readout.gain.item()}\n")

print(f"Run: {RUN} | rule: {args.rule} | CNN: {args.cnn} | KC active: {args.kc_active} | "
      f"trace tau {args.tau}s (decay {TRACE_DECAY:.3f}/step) | steps: {args.steps:,}")
step, episode = 0, 0
streak, streak_start, converged_at = 0, None, None
ep_rewards, ep_lengths = [], []
t0 = time.time()

while step < args.steps:
    s = task.reset(args.seed * 100_000 + episode)
    rule.reset()
    total, n, losses, deltas = 0.0, 0, [], []
    while True:
        eps = max(EPS_END, EPS_START - step / EPS_DECAY * (EPS_START - EPS_END))
        with torch.no_grad():
            qv, layers = q(torch.as_tensor(s[None], device=device), return_layers=True)
        a = random.randrange(len(STEERS)) if random.random() < eps else int(qv.argmax())
        s2, r, term, trunc, _ = task.step(a)
        if args.rule == "dopamine":
            with torch.no_grad():
                q_next = q(torch.as_tensor(s2[None], device=device)).max().item()
            deltas.append(abs(rule.step(layers["kc"][0], a, qv[0, a].item(), r * args.reward_scale, q_next, term)))
        else:
            buf.add(s, a, r * args.reward_scale, s2, float(term))
            if step >= LEARN_START:
                losses.append(update_gradient())
            if step % TARGET_EVERY == 0:
                q_target.load_state_dict(q.state_dict())
        s = s2; total += r; n += 1; step += 1
        if term or trunc:
            break

    episode += 1
    ep_rewards.append(total); ep_lengths.append(n)
    w_change = ((q.W_kc_mbon.detach() - W_start).abs().sum() / W_start.abs().sum()).item()
    w_mean, w_zero, w_max = weight_stats()
    train_log.writerow([episode, step, round(total, 3), n, round(eps, 4),
                        round(float(np.mean(losses)), 5) if losses else "",
                        round(float(np.mean(deltas)), 5) if deltas else "",
                        round(float(np.mean(np.array(deltas) >= args.delta_clip)), 4) if deltas else "",
                        round(w_change, 5),
                        round(w_mean, 4), round(w_zero, 4), round(w_max, 4)])
    train_file.flush()

    if episode % 10 == 0:
        print(f"ep {episode:5d} | steps {step:7d} | eps {eps:.2f} | "
              f"reward {np.mean(ep_rewards[-10:]):7.1f} | length {np.mean(ep_lengths[-10:]):5.0f} | "
              f"W mean x{w_mean:.2f}, zero {100 * w_zero:4.1f}%, max {100 * w_max:4.1f}% | "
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
