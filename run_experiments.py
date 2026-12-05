"""Train several models, one after another or several at once, each with its own log file.

  python run_experiments.py                                   # all 8 conditions, seed 0, one at a time
  python run_experiments.py --parallel 3                      # 3 trainings at the same time
  python run_experiments.py --models baseline apl_topk --seeds 0 1 2 --parallel 3
  python run_experiments.py --part 1/2 --parallel 3           # first half of the list (computer 1)
  python run_experiments.py --part 2/2 --parallel 3           # second half (computer 2)

Running several at once is faster because one training mostly waits for the simulator (one CPU core),
leaving the GPU and other cores idle. Watch the Task Manager: if CPU use is near 100%, use fewer.
Parallel runs give the same results as running them one by one (each run has its own seed).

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
parser.add_argument("--parallel", type=int, default=1, help="number of trainings running at the same time")
parser.add_argument("--threads", type=int, default=None,
                    help="CPU threads per training (default: 2 when parallel, otherwise PyTorch's default)")
args = parser.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(BASE, "runs", "logs")
os.makedirs(LOGS, exist_ok=True)
unknown = set(args.models) - {n for n, _ in ALL}
if unknown:
    raise SystemExit(f"Unknown model(s): {sorted(unknown)}. Choose from: {[n for n, _ in ALL]}")
threads = args.threads if args.threads is not None else (2 if args.parallel > 1 else 0)

jobs = [(f"{n}_s{s}", a + ["--seed", str(s), "--steps", str(args.steps), "--threads", str(threads)])
        for s in args.seeds for n, a in ALL if n in args.models]
k, n = map(int, args.part.split("/"))
jobs = jobs[k - 1::n]
todo = []
for run, a in jobs:
    if os.path.exists(os.path.join(BASE, "runs", run, "checkpoints", "final.pt")):
        print(f"skip {run} (already done)")
    else:
        todo.append((run, a))
print(f"Will train {len(todo)} run(s), {args.parallel} at a time: " + ", ".join(r for r, _ in todo), flush=True)

t_start = time.time()
running, failed = {}, []                                    # run -> (process, log file, start time)
while todo or running:
    while todo and len(running) < args.parallel:
        run, a = todo.pop(0)
        log = open(os.path.join(LOGS, f"{run}.txt"), "w")
        proc = subprocess.Popen([sys.executable, os.path.join(BASE, "train.py")] + a,
                                stdout=log, stderr=subprocess.STDOUT, cwd=BASE)
        running[run] = (proc, log, time.time())
        print(f"started  {run}   (log: runs/logs/{run}.txt)", flush=True)
        time.sleep(5)                                       # stagger simulator start-up
    for run in list(running):
        proc, log, t0 = running[run]
        code = proc.poll()
        if code is None:
            continue
        log.close()
        del running[run]
        if code != 0:
            failed.append(run)
        print(f"finished {run}: {'done' if code == 0 else f'FAILED (exit {code}), see runs/logs/{run}.txt'} "
              f"in {(time.time() - t0) / 60:.0f} min | {len(running)} running, {len(todo)} waiting", flush=True)
    time.sleep(2)

print(f"All done in {(time.time() - t_start) / 60:.0f} min." + (f" Failed: {', '.join(failed)}" if failed else ""))
