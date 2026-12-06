"""Train several models, one after another or several at once, each with its own log file.

  python run_experiments.py --tag g99 --gamma 0.99 --reward_scale 0.01 --parallel 3   # round 2 (all conditions)
  python run_experiments.py --resume_tag g99 --tag g99x --extra_steps 50000 --parallel 3
                                                              # continue every finished g99 run by 50k steps,
                                                              # into new folders <model>_g99x_s0 (g99 runs untouched)
  python run_experiments.py                                   # all conditions, seed 0, one at a time
  python run_experiments.py --parallel 3                      # 3 trainings at the same time
  python run_experiments.py --models baseline apl_topk --seeds 0 1 2 --parallel 3
  python run_experiments.py --part 1/2 --parallel 3           # first half of the list (computer 1)
  python run_experiments.py --part 2/2 --parallel 3           # second half (computer 2)
  python run_experiments.py --models apl_topk baseline --tag g99 --gamma 0.99 --reward_scale 0.01 --parallel 3
                                                              # any train.py option is passed on; --tag keeps these
                                                              # runs separate: runs/apl_topk_g99_s0, ...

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
    # added in round 2
    ("apl_topk_dopamine", ["--model", "apl_topk", "--rule", "dopamine"]),        # Aim 2 on the sparse model
    ("all_trainable_rs01", ["--model", "all_trainable", "--reward_scale", "0.1"]),  # Aim 3: reward-scale sweep
    ("all_trainable_rs1", ["--model", "all_trainable", "--reward_scale", "1.0"]),   #   (its readout is trained, not fixed)
    # added in round 3: connectome APL with one gain per KC class (feedback: per-cell-type scale factors)
    ("apl_conn_ct", ["--model", "apl_conn_ct"]),
    ("ln_apl_conn_ct", ["--model", "ln_apl_conn_ct"]),
]
# Options in an entry (e.g. its own --reward_scale) override the options given on the command line.

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="*", default=[n for n, _ in ALL])
parser.add_argument("--seeds", nargs="*", type=int, default=[0])
parser.add_argument("--steps", type=int, default=150_000)
parser.add_argument("--part", default="1/1", help="k/n: run only the k-th of n equal parts of the list")
parser.add_argument("--parallel", type=int, default=1, help="number of trainings running at the same time")
parser.add_argument("--threads", type=int, default=None,
                    help="CPU threads per training (default: 2 when parallel, otherwise PyTorch's default)")
parser.add_argument("--resume_tag", default=None,
                    help="continue finished runs <model>_<resume_tag>_s<seed> (same settings) into <model>_<tag>_s<seed>")
parser.add_argument("--extra_steps", type=int, default=50_000, help="with --resume_tag: training steps to add")
parser.add_argument("--tag", default="", help="added to run names (e.g. g99 -> apl_topk_g99_s0), so new settings never overwrite old runs")
args, train_extra = parser.parse_known_args()          # unknown options (e.g. --gamma 0.99) go to train.py
if train_extra and not args.tag:
    raise SystemExit(f"You passed training options {train_extra} without --tag. Add --tag so these runs get "
                     f"their own folders and do not mix with (or get skipped because of) existing runs.")

BASE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(BASE, "runs", "logs")
os.makedirs(LOGS, exist_ok=True)
unknown = set(args.models) - {n for n, _ in ALL}
if unknown:
    raise SystemExit(f"Unknown model(s): {sorted(unknown)}. Choose from: {[n for n, _ in ALL]}")
threads = args.threads if args.threads is not None else (2 if args.parallel > 1 else 0)

tag = f"_{args.tag}" if args.tag else ""
if args.resume_tag:
    if not args.tag or train_extra:
        raise SystemExit("With --resume_tag, give a new --tag (e.g. --tag g99x) and no training options: "
                         "settings are taken from the runs being continued.")
    jobs = []
    for s_ in args.seeds:
        for n_, _ in ALL:
            src = f"{n_}_{args.resume_tag}_s{s_}"
            if n_ not in args.models:
                continue
            if not os.path.exists(os.path.join(BASE, "runs", src, "checkpoints", "final.pt")):
                print(f"skip {n_}: no finished run {src} to continue")
                continue
            jobs.append((f"{n_}{tag}_s{s_}", ["--resume", src, "--extra_steps", str(args.extra_steps),
                                             "--name", f"{n_}{tag}_s{s_}", "--threads", str(threads)]))
else:
    jobs = [(f"{n}{tag}_s{s}", ["--seed", str(s), "--steps", str(args.steps), "--threads", str(threads),
                            "--name", f"{n}{tag}_s{s}"] + train_extra + a)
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
if train_extra:
    print(f"Training options for all runs: {' '.join(train_extra)}", flush=True)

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
