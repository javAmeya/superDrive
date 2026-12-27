"""Record one scripted-driver episode from behind the car to drive.mp4."""
import math
import queue

import carla
import imageio
import numpy as np

from carla_env import CarlaDriveEnv


def expert(env):
    transform = env.vehicle.get_transform()
    target = env.route[min(env.route_idx + 5, len(env.route) - 1)].transform.location
    f = transform.get_forward_vector()
    dx, dy = target.x - transform.location.x, target.y - transform.location.y
    angle = math.atan2(f.x * dy - f.y * dx, f.x * dx + f.y * dy)
    v = env.vehicle.get_velocity()
    if env.red_light() or env.car_ahead(8.0):
        return [1.5 * angle, -1.0]
    return [1.5 * angle, 0.5 if math.hypot(v.x, v.y) < 5.0 else 0.0]


env = CarlaDriveEnv()
camera = None
writer = imageio.get_writer("drive.mp4", fps=10)
try:
    env.reset()
    bp = env.world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", "640")
    bp.set_attribute("image_size_y", "368")
    behind = carla.Transform(carla.Location(x=-7.0, z=4.0),
                             carla.Rotation(pitch=-20.0))
    camera = env.world.spawn_actor(bp, behind, attach_to=env.vehicle)
    frames = queue.Queue()
    camera.listen(frames.put)

    for step in range(1000):
        _, _, terminated, truncated, info = env.step(expert(env))
        image = frames.get(timeout=10.0)
        while not frames.empty():  # keep only the newest frame
            image = frames.get()
        bgra = np.frombuffer(image.raw_data, dtype=np.uint8)
        writer.append_data(bgra.reshape(368, 640, 4)[:, :, 2::-1])
        if terminated or truncated:
            print("episode ended:", info)
            break
finally:
    writer.close()
    if camera:
        camera.stop()
        camera.destroy()
    env.close()
print("saved drive.mp4")