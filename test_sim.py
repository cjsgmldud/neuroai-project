import time
import logging
import numpy as np
from gym_duckietown.envs import DuckietownEnv
logging.getLogger("gym-duckietown").setLevel(logging.INFO)  # show graphics info, hide DEBUG

env = DuckietownEnv(
    seed=123,
    map_name="loop_empty",
    domain_rand=False,
    camera_width=640,
    camera_height=480,
    accept_start_angle_deg=4,
    full_transparency=True,
)

def steer(env):
    lane = env.get_lane_pos2(env.cur_pos, env.cur_angle)
    return np.array([0.2, 10 * lane.dist + 1 * lane.angle_rad])

# 1. Speed test: 300 steps, rendering only the camera image (as in training)
env.reset()
start = time.time()
for t in range(300):
    try:
        obs, reward, done, info = env.step(steer(env))
    except Exception:
        env.reset()
elapsed = time.time() - start
print(f"Speed: {300 / elapsed:.0f} steps per second")

# 2. Watch it drive in a live window for about 20 seconds
env.reset()
for t in range(600):
    try:
        obs, reward, done, info = env.step(steer(env))
    except Exception:
        print(f"Left the lane at step {t}")
        break
    env.render()
    if done:
        break

env.close()