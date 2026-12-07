# Running a trained fly policy on the Duckiebot

Everything the robot needs is in this folder:

| File | What it is |
|---|---|
| `policies/<run>.npz` | a trained model, exported by `export_model.py` (NumPy only, no PyTorch) |
| `policies/<run>.json` | which run/checkpoint/settings it came from |
| `fly_policy.py` | runs the model: camera image -> steering choice |
| `fly_policy_node.py` | ROS node: robot camera -> model -> driving command |
| `run_on_robot.sh` | starts the node on the robot in a Duckietown container that is already installed |
| `offline_check.py` | optional: run policies on a recorded robot video, without driving |

## 1. Get the policies (your laptop)

```
git pull
```
New policies appear in `duckiebot/policies/`.

## 2. Copy this folder to the robot

Replace `entebot209.local` with the robot's IP if the name does not resolve (default password `quackquack`).
```
ssh duckie@entebot209.local "rm -rf ~/fly"
scp -r duckiebot duckie@entebot209.local:~/fly
```
(Run both lines each time you update, so the robot has exactly the repo's version. Works in Windows Command Prompt too.)

## 3. Run it on the robot

```
ssh -t duckie@entebot209.local
bash ~/fly/run_on_robot.sh                                  # lists the policies
bash ~/fly/run_on_robot.sh apl_topk_g99_s0 --dry_run        # robot does NOT move; logs actions + decisions/s
bash ~/fly/run_on_robot.sh apl_topk_g99_s0 --speed_scale 0.7
```

Order for a first test:
1. `--dry_run` with the robot in a lane: does the logged action make sense when you turn it by hand?
   Check the log shows a decent rate (decisions/s); much slower than ~10/s means turns will come late.
2. Wheels lifted off the ground, no `--dry_run`: wheels turn sensibly, Ctrl+C stops them.
3. On the track, `--speed_scale 0.7`, then `1.0`.

Safety: Ctrl+C stops the robot; it also stops when no camera image arrives for 0.5 s.
Keep the robot in manual (joystick) mode; do not start the built-in lane following (`a` key), it would fight the policy.

## If something does not work

- **No image / no movement:** on the robot, check the topic names
  `docker exec -it ros rostopic list | grep -E "camera_node/image/compressed|car_cmd"`
  (container name may differ: `docker ps`). If the command topic is different, add `--cmd_topic /<name>`.
- **"No Duckietown ROS image found":** `docker images`, then `IMAGE=duckietown/dt-core:<tag> bash ~/fly/run_on_robot.sh ...`
- **Drifts while the log says "straight" (steer +0.0):** recalibrate the wheel trim; the policy sends the same
  (v, omega) as in the simulator and the robot's own calibration turns them into wheel speeds.
- **Steers oddly:** record a video from the robot camera and run
  `python duckiebot/offline_check.py --video lane.mp4 --policies duckiebot/policies/*.npz`
  to see each policy's choices frame by frame.

## Adding a policy (whoever has the trained runs)

```
python export_model.py --run apl_topk_g99_s0          # best checkpoint; checks NumPy == PyTorch
git add duckiebot/policies && git commit -m "Policy apl_topk_g99_s0" && git push
```
