import time
import logging
import numpy as np
import torch
import imageio
from gym_duckietown.envs import DuckietownEnv
from connectome_net import ConnectomeQNet, preprocess
logging.getLogger("gym-duckietown").setLevel(logging.WARNING)

device = "cuda" if torch.cuda.is_available() else "cpu"
env = DuckietownEnv(seed=0, map_name="loop_empty", domain_rand=False,
                    camera_width=160, camera_height=120)
net = ConnectomeQNet().to(device)
n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
print(f"Device: {device} | trainable parameters: {n_train:,}")

# 1. Simulator speed at training resolution, collecting frames with the rule-based steering
frames = []
obs = env.reset()
start = time.time()
for t in range(300):
    try:
        lane = env.get_lane_pos2(env.cur_pos, env.cur_angle)
    except Exception:
        obs = env.reset()
        continue
    obs, reward, done, info = env.step(np.array([0.2, 10 * lane.dist + lane.angle_rad]))
    frames.append(preprocess(obs))
    if done:
        obs = env.reset()
sim_time = (time.time() - start) / 300
imageio.imwrite("sample_input.png", frames[len(frames) // 2].transpose(1, 2, 0))

# 2. Activation size in each layer (untrained network, batch of 64 frames)
batch = torch.as_tensor(np.stack(frames[:64])).to(device)
with torch.no_grad():
    q, layers = net(batch, return_layers=True)
print("\nLayer   mean      max       fraction active")
for name, a in list(layers.items()) + [("Q", q)]:
    print(f"{name:6s} {a.mean().item():9.4f} {a.max().item():9.4f} {(a > 0).float().mean().item():8.2f}")

# 3. Network speed: one action choice, and one DQN-style update on a batch of 64
def sync():
    if device == "cuda":
        torch.cuda.synchronize()

opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-4)
single = batch[:1]
sync(); start = time.time()
for _ in range(200):
    with torch.no_grad():
        net(single)
sync(); act_time = (time.time() - start) / 200

sync(); start = time.time()
for _ in range(100):
    loss = net(batch).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
sync(); update_time = (time.time() - start) / 100

step_time = sim_time + act_time + update_time
print(f"\nSimulator step: {1000 * sim_time:.1f} ms | action choice: {1000 * act_time:.1f} ms "
      f"| update: {1000 * update_time:.1f} ms")
print(f"Estimated training speed: {1 / step_time:.0f} steps per second "
      f"({3600 / step_time / 1000:.0f}k steps per hour)")
env.close()