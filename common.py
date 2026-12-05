"""Shared task settings for every model, so all runs drive under identical conditions.

Seed ranges (kept apart so training never sees evaluation or test starts):
  training episodes   seed * 100_000 + episode
  encoder data        300_000 + episode
  calibration         500_000 + 1_000 * seed
  test (final)        777_000 + i      (evaluate_models.py, 20 starts)
  evaluation (train)  999_000 + i      (every EVAL_EVERY episodes, 5 starts)
"""
import logging
import numpy as np

SPEED = 0.2
STEERS = [-2.0, -1.0, 0.0, 1.0, 2.0]
MAX_LEN = 500
MAP = "loop_empty"
CAM_W, CAM_H = 160, 120

ENCODER_SEED = 300_000
CAL_SEED = 500_000
TEST_SEED = 777_000
EVAL_SEED = 999_000


def preprocess(obs):
    """Camera image (120 x 160 x 3, uint8 RGB) -> (3, 40, 80) uint8: crop top third, downsample by 2."""
    img = obs[40:, :, :][::2, ::2, :]
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def make_env(seed=0, domain_rand=False):
    from gym_duckietown.envs import DuckietownEnv
    logging.getLogger("gym-duckietown").setLevel(logging.WARNING)
    # distortion=True renders the Duckiebot's wide-angle (fisheye) lens, so simulator images look like
    # the raw images from the real robot's camera
    env = DuckietownEnv(seed=seed, map_name=MAP, domain_rand=bool(domain_rand), distortion=True,
                        camera_width=CAM_W, camera_height=CAM_H)
    logging.getLogger("gym-duckietown").setLevel(logging.WARNING)
    return env


def lane_pos(env):
    """Lane position of the robot, or None if it is not in a lane."""
    try:
        return env.get_lane_pos2(env.cur_pos, env.cur_angle)
    except Exception:
        return None


class LaneTask:
    """Seeded starts, 500-step cap, reward = lane alignment - 5 x distance from center, -10 for leaving the lane."""

    def __init__(self, env):
        self.env = env

    def reset(self, seed):
        attempt = 0
        while True:
            self.env.seed(seed + 1000 * attempt)
            obs = self.env.reset()
            if lane_pos(self.env) is not None:
                break
            attempt += 1
        self.t = 0
        return preprocess(obs)

    def step(self, a):
        """Returns obs, reward, terminated, truncated, lane position (None if off the lane)."""
        obs, _, done, _ = self.env.step(np.array([SPEED, STEERS[a]]))
        self.t += 1
        lp = lane_pos(self.env)
        if lp is None or done:
            return preprocess(obs), -10.0, True, False, None
        reward = lp.dot_dir - 5 * abs(lp.dist)
        return preprocess(obs), reward, False, self.t >= MAX_LEN, lp
