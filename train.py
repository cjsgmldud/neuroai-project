"""Train any model of the final project. Same task, encoder, exploration, evaluation and budget for all.

  python train.py --model baseline                     # KC->MBON by gradients, no inhibition
  python train.py --model apl_topk                     # Aim 1: APL as top-10% (k-winners-take-all)
  python train.py --model apl_conn                     # Aim 1: APL wired from the hemibrain (needs download_apl.py)
  python train.py --model ln                           # Aim 1: LN divisive normalization
  python train.py --model ln_apl_topk                  # Aim 1: both
  python train.py --model ln_apl_conn                  # Aim 1: both, connectome APL
  python train.py --model baseline --rule dopamine     # Aim 2: KC->MBON by the dopamine rule
  python train.py --model all_trainable                # Aim 3: all layers trainable (dense), trained readout
  add --seed 1, --seed 2 for repeats; --steps 3000 for a quick test
  python train.py --resume apl_topk_g99_s0 --extra_steps 50000 --name apl_topk_g99x_s0
                                                       # continue a finished run (same settings) into a NEW folder;
                                                       # the source run is not changed

Learning rules (the ONLY difference between Baseline and Aim 2):
  gradient   DQN on the trainable parameters (replay buffer, target network, Huber loss)
  dopamine   online TD-error rule at KC->MBON with KC eligibility traces (see train_dopamine.py for
             the full description; identical rule and defaults)
Both use the same reward scaling, discount and the same KC->MBON constraints (connectome synapses only,
0 <= w <= w_max, per-MBON homeostatic scaling), so the comparison isolates the learning rule.

Output: runs/<model>[_dopamine][_shuffled]_s<seed>/ with config.json, train_log.csv, eval_log.csv,
summary.txt and checkpoints/ (ep00000 = before learning, ep<N> at every evaluation, best.pt, final.pt).
"""
import os, csv, json, math, time, random, shutil, argparse
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from common import (make_env, LaneTask, STEERS, MAX_LEN, CAL_SEED, EVAL_SEED)
from bio_net import BioQNet, make_config, PRESETS

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=list(PRESETS), default="baseline")
parser.add_argument("--rule", choices=["gradient", "dopamine"], default="gradient")
parser.add_argument("--encoder", default="runs/encoder/encoder.pt")
parser.add_argument("--domain_rand", type=int, default=1, help="1 = simulator domain randomization (for the real robot)")
parser.add_argument("--steps", type=int, default=150_000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--name", default=None, help="run folder name (default: built from options)")
parser.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = default; 1-2 when running several trainings at once)")
# model overrides
parser.add_argument("--kc_active", type=float, default=None)
parser.add_argument("--ln_m", type=float, default=None)
parser.add_argument("--orn_noise", type=float, default=None)
parser.add_argument("--shuffle", action="store_true")
# learning (shared)
parser.add_argument("--gamma", type=float, default=0.9)
parser.add_argument("--reward_scale", type=float, default=0.1)
parser.add_argument("--w_max", type=float, default=5.0, help="max KC->MBON weight, x mean initial weight")
parser.add_argument("--no_homeostasis", action="store_true")
# gradient rule
parser.add_argument("--lr", type=float, default=1e-4)
# dopamine rule (same defaults as train_dopamine.py)
parser.add_argument("--eta", type=float, default=0.05)
parser.add_argument("--kappa", type=float, default=1.0)
parser.add_argument("--tau", type=float, default=0.5)
parser.add_argument("--delta_clip", type=float, default=1.0)
parser.add_argument("--resume", default=None, help="run folder to continue from (its final.pt); settings are taken from it")
parser.add_argument("--extra_steps", type=int, default=50_000, help="with --resume: training steps to add")
args = parser.parse_args()

SRC = None
if args.resume:
    SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", args.resume)
    if not os.path.exists(os.path.join(SRC, "checkpoints", "final.pt")):
        raise SystemExit(f"Cannot resume: {SRC}/checkpoints/final.pt not found")
    prev = json.load(open(os.path.join(SRC, "config.json")))
    keep = {k: getattr(args, k) for k in ["name", "threads", "resume", "extra_steps", "encoder"]}
    for k, v in prev["train"].items():                     # identical settings to the source run
        if k not in keep:
            setattr(args, k, v)
    for k, v in keep.items():
        setattr(args, k, v)
    cfg = prev["model"]
    prev_train = pd.read_csv(os.path.join(SRC, "train_log.csv"))
    START_STEP, START_EPISODE = int(prev_train.total_steps.iloc[-1]), int(prev_train.episode.iloc[-1])
    args.steps = START_STEP + args.extra_steps
else:
    cfg = make_config(args.model, kc_active=args.kc_active, ln_m=args.ln_m, orn_noise=args.orn_noise,
                      shuffle=args.shuffle or None, seed=args.seed, readout_seed=args.seed)
    START_STEP, START_EPISODE = 0, 0
if args.rule == "dopamine" and (cfg["layers"] != "connectome" or cfg["trainable"] != "kc_mbon"):
    raise SystemExit("The dopamine rule only applies to connectome models where only KC->MBON learns.")

BASE = os.path.dirname(os.path.abspath(__file__))
run_name = args.name or (f"{args.resume}_cont" if args.resume else None) or (args.model + ("_dopamine" if args.rule == "dopamine" else "")
                         + ("_shuffled" if cfg["shuffle"] else "") + f"_s{args.seed}")
RUN = os.path.join(BASE, "runs", run_name)
CKPT = os.path.join(RUN, "checkpoints")
os.makedirs(CKPT, exist_ok=True)

EPS_START, EPS_END, EPS_DECAY = 1.0, 0.05, 60_000
EVAL_EVERY, EVAL_EPISODES = 50, 5
CONVERGE_LEN, CONVERGE_STREAK = 0.95 * MAX_LEN, 3
BATCH, BUFFER, LEARN_START, TARGET_EVERY = 64, 50_000, 5_000, 2_000

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
if args.threads > 0:
    torch.set_num_threads(args.threads)
device = "cuda" if torch.cuda.is_available() else "cpu"

env = make_env(seed=args.seed, domain_rand=args.domain_rand)
DT = getattr(env, "delta_time", 1 / 30)
TRACE_DECAY = math.exp(-DT / args.tau)
task = LaneTask(env)

# ---------- model: frozen shared encoder, then calibration (or: continue a finished run) ----------
if SRC:
    q = BioQNet(cfg)
    q.load_state_dict(torch.load(os.path.join(SRC, "checkpoints", "final.pt"), map_location="cpu"))
    calibration, enc_meta = prev["calibration"], prev.get("encoder", {})
    for f in os.listdir(os.path.join(SRC, "checkpoints")):     # keep earlier checkpoints for videos
        if f.startswith("ep") or f == "best.pt":
            shutil.copy2(os.path.join(SRC, "checkpoints", f), os.path.join(CKPT, f))
enc_path = args.encoder if os.path.isabs(args.encoder) else os.path.join(BASE, args.encoder)
if not SRC and not os.path.exists(enc_path):
    raise SystemExit(f"Encoder not found: {enc_path}\nRun python pretrain_encoder.py first.")
if not SRC:
    q = BioQNet(cfg)
    q.cnn.load_state_dict(torch.load(enc_path, map_location="cpu"))
    enc_meta_path = os.path.join(os.path.dirname(enc_path), "encoder_meta.json")
    enc_meta = json.load(open(enc_meta_path)) if os.path.exists(enc_meta_path) else {}

    frames, s = [], task.reset(CAL_SEED + 1_000 * args.seed)
    while len(frames) < 300:                               # random driving, separate seeds
        frames.append(s)
        s, _, term, trunc, _ = task.step(random.randrange(len(STEERS)))
        if term or trunc:
            s = task.reset(CAL_SEED + 1_000 * args.seed + len(frames))
    calibration = q.calibrate(torch.as_tensor(np.stack(frames)))
q = q.to(device)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

params = q.trainable_parameters()
n_trainable = sum(p.numel() for p in params)
if cfg["layers"] == "connectome":
    MASK = q.mask_kc_mbon
    W_start = q.W_kc_mbon.detach().clone()
    if SRC:                                                # constraints refer to the weights before ANY learning
        W_start = torch.load(os.path.join(SRC, "checkpoints", "ep00000.pt"), map_location=device)["W_kc_mbon"]
    W_REF = W_start[MASK > 0].mean().item()
    W_MAX = args.w_max * W_REF
    COL_TOTAL = W_start.sum(0)
    n_trainable = int(MASK.sum().item()) if cfg["trainable"] == "kc_mbon" else n_trainable


def constrain():
    """Connectome models: KC->MBON synapses only, 0 <= w <= w_max, each MBON's total input kept constant."""
    if cfg["layers"] != "connectome":
        return
    with torch.no_grad():
        W = q.W_kc_mbon
        W.mul_(MASK).clamp_(0.0, W_MAX)
        if not args.no_homeostasis:
            W.mul_(COL_TOTAL / W.sum(0).clamp_min(1e-12))
            W.clamp_(max=W_MAX)


class DopamineRule:
    """Identical to train_dopamine.py."""

    def __init__(self):
        self.e = torch.zeros(len(STEERS), q.sizes["kc"], device=device)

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
        e_hat = self.e / peak
        plast = e_hat - args.kappa * e_hat.mean(1, keepdim=True)
        target = q.readout.minus if delta > 0 else q.readout.plus
        with torch.no_grad():
            q.W_kc_mbon.add_(-args.eta * W_REF * abs(delta) * plast.T @ target)
        constrain()
        return delta


class Replay:
    """Stores the 51 glomerulus values of each state (the CNN is frozen), not the camera image:
    ~190x less memory, and learning updates skip the CNN."""

    def __init__(self, n, shape):
        self.s = np.zeros((n, *shape), np.float32)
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
        return [torch.as_tensor(x[idx], device=device) for x in (self.s, self.a, self.r, self.s2, self.d)]


rule = DopamineRule() if args.rule == "dopamine" else None
if args.rule == "gradient":
    q_target = BioQNet(cfg).to(device)
    q_target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(params, lr=args.lr)
    buf = Replay(BUFFER, (q.cnn[-2].out_features,))


def update_gradient():
    S, A, R, S2, D = buf.sample(BATCH)
    with torch.no_grad():
        target = R + args.gamma * (1 - D) * q_target.forward_from_glom(S2).max(1).values
    pred = q.forward_from_glom(S).gather(1, A[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(pred, target)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 10.0)
    opt.step()
    constrain()
    return loss.item()


def act(s):
    with torch.no_grad():
        return int(q(torch.as_tensor(s[None], device=device)).argmax())


def evaluate():
    rewards, lengths, devs, heads, kc_frac = [], [], [], [], []
    for i in range(EVAL_EPISODES):
        s = task.reset(EVAL_SEED + i)
        total, n, dist, angle = 0.0, 0, [], []
        while True:
            with torch.no_grad():
                qv, L = q(torch.as_tensor(s[None], device=device), return_layers=True)
            kc_frac.append((L["kc"] > 0).float().mean().item())
            s, r, term, trunc, lp = task.step(int(qv.argmax()))
            total += r; n += 1
            if lp is not None:
                dist.append(abs(lp.dist)); angle.append(lp.angle_rad)
            if term or trunc:
                break
        rewards.append(total); lengths.append(n)
        if dist:
            devs.append(np.mean(dist)); heads.append(np.std(angle))
    return (np.mean(rewards), np.std(rewards), np.mean(lengths), np.std(lengths),
            np.mean(devs) if devs else np.nan, np.mean(heads) if heads else np.nan, np.mean(kc_frac))


with open(os.path.join(RUN, "config.json"), "w") as f:
    json.dump({"run": run_name, "model": cfg, "preset": args.model, "rule": args.rule, "train": vars(args),
               "calibration": calibration, "encoder": {"path": args.encoder, **enc_meta},
               "trainable_weights": n_trainable, "dt": DT,
               "resumed_from": args.resume, "start_step": START_STEP}, f, indent=2)
if not SRC:
    torch.save(q.state_dict(), os.path.join(CKPT, "ep00000.pt"))  # before any learning

if SRC:                                                    # logs continue from the source run
    shutil.copy2(os.path.join(SRC, "train_log.csv"), os.path.join(RUN, "train_log.csv"))
    shutil.copy2(os.path.join(SRC, "eval_log.csv"), os.path.join(RUN, "eval_log.csv"))
    train_file = open(os.path.join(RUN, "train_log.csv"), "a", newline="")
    eval_file = open(os.path.join(RUN, "eval_log.csv"), "a", newline="")
    train_log, eval_log = csv.writer(train_file), csv.writer(eval_file)
else:
    train_file = open(os.path.join(RUN, "train_log.csv"), "w", newline="")
    train_log = csv.writer(train_file)
    train_log.writerow(["episode", "total_steps", "reward", "length", "epsilon", "mean_loss", "delta_abs_mean"])
    eval_file = open(os.path.join(RUN, "eval_log.csv"), "w", newline="")
    eval_log = csv.writer(eval_file)
    eval_log.writerow(["episode", "total_steps", "reward_mean", "reward_sd", "length_mean", "length_sd",
                       "lane_dev_mean", "heading_sd", "kc_frac_active"])

print(f"Run: {RUN} | model: {args.model} | rule: {args.rule} | trainable weights: {n_trainable:,} "
      f"| domain rand: {args.domain_rand} | device: {device} | steps: {args.steps:,}", flush=True)
step, episode = START_STEP, START_EPISODE
streak, streak_start, converged_at = 0, None, None
best = (-1.0, -1e9)
if SRC:                                                    # carry over best checkpoint and convergence streak
    prev_eval = pd.read_csv(os.path.join(SRC, "eval_log.csv"))
    for _, r in prev_eval.iterrows():
        best = max(best, (r.length_mean, r.reward_mean))
        if r.length_mean >= CONVERGE_LEN:
            streak += 1
            if streak == 1:
                streak_start = int(r.episode)
            if streak >= CONVERGE_STREAK and converged_at is None:
                converged_at = streak_start
        else:
            streak = 0
    print(f"Resuming {args.resume} at step {START_STEP:,} (episode {START_EPISODE}); training to step {args.steps:,}", flush=True)
ep_rewards, ep_lengths = [], []
t0 = time.time()

while step < args.steps:
    s = task.reset(args.seed * 100_000 + episode)
    with torch.no_grad():
        g = q.encode(torch.as_tensor(s[None], device=device))      # glomerulus values of the current state
    if rule:
        rule.reset()
    total, n, losses, deltas = 0.0, 0, [], []
    while True:
        eps = max(EPS_END, EPS_START - step / EPS_DECAY * (EPS_START - EPS_END))
        with torch.no_grad():
            qv, layers = q.forward_from_glom(g, return_layers=True)
        a = random.randrange(len(STEERS)) if random.random() < eps else int(qv.argmax())
        s2, r, term, trunc, _ = task.step(a)
        with torch.no_grad():
            g2 = q.encode(torch.as_tensor(s2[None], device=device))  # CNN runs once per camera frame
        if rule:
            with torch.no_grad():
                q_next = q.forward_from_glom(g2).max().item()
            deltas.append(abs(rule.step(layers["kc"][0], a, qv[0, a].item(), r * args.reward_scale, q_next, term)))
        else:
            buf.add(g[0].cpu().numpy(), a, r * args.reward_scale, g2[0].cpu().numpy(), float(term))
            if step - START_STEP >= LEARN_START:             # (replay buffer starts empty, also when resuming)
                losses.append(update_gradient())
            if step % TARGET_EVERY == 0:
                q_target.load_state_dict(q.state_dict())
        s, g = s2, g2; total += r; n += 1; step += 1
        if term or trunc:
            break

    episode += 1
    ep_rewards.append(total); ep_lengths.append(n)
    train_log.writerow([episode, step, round(total, 3), n, round(eps, 4),
                        round(float(np.mean(losses)), 5) if losses else "",
                        round(float(np.mean(deltas)), 5) if deltas else ""])
    train_file.flush()
    if episode % 10 == 0:
        print(f"ep {episode:5d} | steps {step:7d} | eps {eps:.2f} | reward {np.mean(ep_rewards[-10:]):7.1f} "
              f"| length {np.mean(ep_lengths[-10:]):5.0f} | {(time.time() - t0) / 60:5.1f} min", flush=True)

    if episode % EVAL_EVERY == 0:
        r_mean, r_sd, l_mean, l_sd, dev, head, kcf = evaluate()
        eval_log.writerow([episode, step, round(r_mean, 3), round(r_sd, 3), round(l_mean, 1), round(l_sd, 1),
                           round(dev, 4), round(head, 4), round(kcf, 4)])
        eval_file.flush()
        torch.save(q.state_dict(), os.path.join(CKPT, f"ep{episode:05d}.pt"))
        if (l_mean, r_mean) > best:
            best = (l_mean, r_mean)
            torch.save(q.state_dict(), os.path.join(CKPT, "best.pt"))
        print(f"  EVAL ep {episode}: reward {r_mean:.1f} +/- {r_sd:.1f} | length {l_mean:.0f} +/- {l_sd:.0f} "
              f"| lane dev {dev:.3f} | heading SD {head:.3f} | KCs active {100 * kcf:.1f}%", flush=True)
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
if not os.path.exists(os.path.join(CKPT, "best.pt")):
    torch.save(q.state_dict(), os.path.join(CKPT, "best.pt"))
with open(os.path.join(RUN, "summary.txt"), "w") as f:
    f.write(f"episodes: {episode}\nsteps: {step}\nconverged_at_episode: {converged_at}\n"
            f"best_eval_length: {best[0]}\nminutes: {(time.time() - t0) / 60:.1f}\n"
            + (f"resumed_from: {args.resume} at step {START_STEP}\n" if SRC else ""))
print(f"Done: {episode} episodes, {step} steps, converged at episode {converged_at}")
train_file.close(); eval_file.close(); env.close()
