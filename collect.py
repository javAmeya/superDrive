"""Collect driving episodes with a noisy scripted driver."""
import argparse
import glob
import math
import os
import time

import numpy as np

from storage import save_episode


def expert(env):
    transform = env.vehicle.get_transform()
    target = env.route[min(env.route_idx + 5, len(env.route) - 1)].transform.location
    f = transform.get_forward_vector()
    dx, dy = target.x - transform.location.x, target.y - transform.location.y
    angle = math.atan2(f.x * dy - f.y * dx, f.x * dx + f.y * dy)
    v = env.vehicle.get_velocity()
    if env.red_light() or env.car_ahead(8.0):
        accel = -1.0
    else:
        accel = 0.5 if math.hypot(v.x, v.y) < 5.0 else 0.0
    return np.array([1.5 * angle, accel], dtype=np.float32)


def add_step(episode, obs, action, reward, terminated, truncated):
    for key, value in (("image", obs["image"]), ("vector", obs["vector"]),
                       ("action", action), ("reward", np.float32(reward)),
                       ("terminated", terminated), ("truncated", truncated)):
        episode.setdefault(key, []).append(value)


def saved_steps(folder):
    total = 0
    for path in glob.glob(os.path.join(folder, "episode_*.npz")):
        with np.load(path) as data:
            total += len(data["reward"]) - 1
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/content/drive/MyDrive/dreamer-carla/replay")
    parser.add_argument("--steps", type=int, default=50000, help="total agent steps")
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--bad-noise", type=float, default=0.4)
    parser.add_argument("--bad-fraction", type=float, default=0.3)
    args = parser.parse_args()

    total = saved_steps(args.out)
    print(f"{total} steps already saved")
    rng = np.random.default_rng()
    from carla_env import CarlaDriveEnv  # only this needs CARLA

    env = CarlaDriveEnv(seed=int(time.time()))  # new routes on every run
    try:
        while total < args.steps:
            start = time.time()
            obs, _ = env.reset()
            episode = {}
            add_step(episode, obs, np.zeros(env.action_dim, np.float32),
                     0.0, False, False)
            terminated = truncated = False
            # some episodes drive badly, so the model also sees crashes
            noise = args.bad_noise if rng.random() < args.bad_fraction else args.noise
            while not (terminated or truncated):
                action = expert(env) + rng.normal(0.0, noise, env.action_dim)
                action = np.clip(action, -1.0, 1.0).astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                add_step(episode, obs, action, reward, terminated, truncated)

            save_episode(args.out, episode)
            length = len(episode["reward"]) - 1
            total += length
            print(f"saved {length} steps, total {total}, "
                  f"return {sum(episode['reward']):.1f}, "
                  f"crash {info['collision']}, off lane {info['off_lane']}, "
                  f"{(time.time() - start) / length:.3f} s/step")
    finally:
        env.close()


if __name__ == "__main__":
    main()