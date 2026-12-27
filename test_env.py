"""Smoke test: a scripted driver follows the route, turns and all."""
import argparse
import math

from carla_env import CarlaDriveEnv

COMMANDS = ["follow", "left", "straight", "right"]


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
    return [1.5 * angle, accel]


parser = argparse.ArgumentParser()
parser.add_argument("--host", default="localhost")
parser.add_argument("--port", type=int, default=2000)
args = parser.parse_args()

env = CarlaDriveEnv(host=args.host, port=args.port)
try:
    obs, _ = env.reset()
    print("image:", obs["image"].shape, "vector:", obs["vector"].shape)
    for step in range(600):
        obs, reward, terminated, truncated, info = env.step(expert(env))
        if step % 20 == 0:
            command = COMMANDS[obs["vector"][:4].argmax()]
            print(f"step {step:3d} {command:8s} reward {reward:6.2f} "
                  f"speed {info['speed']:.2f} offset {info['offset']:.2f}")
        if terminated or truncated:
            print("episode ended:", info)
            obs, _ = env.reset()
finally:
    env.close()