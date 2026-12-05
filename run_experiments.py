"""Train several models one after another (each with its own log file), e.g. overnight.

  python run_experiments.py                                   # all 8 conditions, seed 0
  python run_experiments.py --models baseline apl_topk --seeds 0 1 2
  python run_experiments.py --part 1/2                        # first half of the list (computer 1)
  python run_experiments.py --part 2/2                        # second half (computer 2)

Skips runs that already have a final checkpoint. Logs: runs/logs/<run>.txt
"""
import os, sys, subprocess, argparse, time

ALL = [  # (name, train.py arguments)
    ("baseline", ["--model", "baseline"]),
    ("apl_topk", ["--model", "apl_topk"]),
    ("apl_conn", ["--model", "apl_conn"]),
    ("ln", ["--model", "ln"]),
    ("ln_apl_topk", ["--model", "ln_apl_topk"]),
    ("ln_apl_conn", ["--model", "ln_apl_conn"]),
    ("baseline_dopamine", ["--model", "baseline", "--rule", "dopamine"]),
    ("all_trainable", ["--model", "all_trainable"]),
]

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="*", default=[n for n, _ in ALL])
parser.add_argument("--seeds", nargs="*", type=int, default=[0])
parser.add_argument("--steps", type=int, default=150_000)
parser.add_argument("--part", default="1/1", help="k/n: run only the k-th of n equal parts of the list")
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE, "runs", "logs"), exist_ok=True)
jobs = [(f"{n}_s{s}", a + ["--seed", str(s), "--steps", str(args.steps)])
        for s in args.seeds for n, a in ALL if n in args.models]
k, n = map(int, args.part.split("/"))
jobs = jobs[k - 1::n]
print("Will train:", ", ".join(j for j, _ in jobs))
for run, a in jobs:
    if os.path.exists(os.path.join(BASE, "runs", run, "checkpoints", "final.pt")):
        print(f"skip {run} (already done)")
        continue
    t0 = time.time()
    print(f"training {run} ...", flush=True)
    with open(os.path.join(BASE, "runs", "logs", f"{run}.txt"), "w") as log:
        code = subprocess.call([sys.executable, os.path.join(BASE, "train.py")] + a, stdout=log, stderr=subprocess.STDOUT, cwd=BASE)
    print(f"  {run}: {'done' if code == 0 else f'FAILED (exit {code}), see runs/logs/{run}.txt'} "
          f"in {(time.time() - t0) / 60:.0f} min", flush=True)
