"""Before driving: run exported policies on a video recorded from the robot's camera, and see what they would do.

  python duckiebot/offline_check.py --video lane.mp4 --policies runs/baseline_s0/export/policy.npz runs/apl_topk_s0/export/policy.npz

For each policy: a CSV of the chosen action per frame, a summary of how often each steering level is
chosen, and a video with the steering choice drawn on each frame (green bar = chosen steering).
Sensible behavior: mostly "straight" on straight lane segments, turning the right way in curves,
and not stuck on one extreme steering value.
Needs only NumPy and OpenCV (plus pandas for the CSV).
"""
import os, sys, argparse
import numpy as np
import cv2
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fly_policy import FlyPolicy, STEERS  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True, help="video file, or a folder of .jpg/.png frames")
parser.add_argument("--policies", nargs="+", required=True)
parser.add_argument("--out", default="offline_check")
parser.add_argument("--every", type=int, default=1, help="use every n-th frame")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)


def frames():
    if os.path.isdir(args.video):
        files = sorted(f for f in os.listdir(args.video) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        for f in files[::args.every]:
            yield cv2.imread(os.path.join(args.video, f))
    else:
        cap, i = cv2.VideoCapture(args.video), 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if i % args.every == 0:
                yield bgr
            i += 1


bgr_frames = list(frames())
print(f"{len(bgr_frames)} frames")
for path in args.policies:
    name = os.path.basename(os.path.dirname(os.path.dirname(path))) or os.path.splitext(os.path.basename(path))[0]
    policy = FlyPolicy(path, noise=False)
    rows, h, w = [], *bgr_frames[0].shape[:2]
    writer = cv2.VideoWriter(os.path.join(args.out, f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
    for i, bgr in enumerate(bgr_frames):
        steer, info = policy.act(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        rows.append({"frame": i, "action": info["action"], "steer": steer, **{f"q{a}": v for a, v in enumerate(info["q"])}})
        img = bgr.copy()
        for a in range(len(STEERS)):                       # 5 boxes, chosen one green
            x0 = int(w * (0.3 + 0.08 * a))
            cv2.rectangle(img, (x0, h - 40), (x0 + int(0.07 * w), h - 15),
                          (0, 200, 0) if a == info["action"] else (200, 200, 200), -1)
        cv2.putText(img, f"{name}: steer {steer:+.0f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(img, f"{name}: steer {steer:+.0f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(img)
    writer.release()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
    share = df.steer.value_counts(normalize=True).reindex(STEERS, fill_value=0)
    print(f"{name}: " + " | ".join(f"steer {s:+.0f}: {100 * p:4.1f}%" for s, p in share.items()))
print(f"Videos and CSVs in {args.out}/")
