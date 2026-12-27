"""Urban driving environment with traffic and turns for CARLA 0.9.15 (Gymnasium-style API)."""
import math
import queue
import random

import carla
import numpy as np


FOLLOW, LEFT, STRAIGHT, RIGHT = range(4)


class CarlaDriveEnv:
    """obs: {"image": uint8 RGB (3, size, size),
          "vector": float32 [follow, left, straight, right, speed/10, red_light]}
    action: [steer, accel], both in [-1, 1].

    accel > 0 is throttle, accel < 0 is brake.
    """

    action_dim = 2
    vector_dim = 6

    def __init__(self, host="localhost", port=2000, town="Town01", image_size=64,
                 action_repeat=2, dt=0.05, target_speed=6.0, max_steps=1000,
                 route_length=200, num_vehicles=5, tm_port=8000, seed=0):
        self.image_size = image_size
        self.action_repeat = action_repeat
        self.target_speed = target_speed  # m/s
        self.max_steps = max_steps
        self.route_length = route_length  # metres
        self.num_vehicles = num_vehicles
        self.npcs = []
        self.rng = random.Random(seed)

        self.client = carla.Client(host, port)
        self.client.set_timeout(60.0)
        self.world = self.client.get_world()
        if not self.world.get_map().name.endswith(town):
            self.world = self.client.load_world(town)
        self.original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = dt
        self.world.apply_settings(settings)
        self.map = self.world.get_map()
        self.tm_port = tm_port
        self.tm = self.client.get_trafficmanager(tm_port)
        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(seed)
        self.tm.set_global_distance_to_leading_vehicle(2.5)

        self.vehicle = self.camera = self.collision_sensor = None
        self.images = queue.Queue()
        self.collided = False

    # ---------- public API ----------
    def reset(self):
        self._destroy_actors()
        self.world.tick()  # apply the removals
        self._spawn()
        self._spawn_traffic()
        self.steps = 0
        self.slow_steps = 0
        self.route_idx = 0
        self.prev_steer = 0.0
        for _ in range(10):  # let the car settle on the road
            self.vehicle.apply_control(carla.VehicleControl(brake=1.0))
            image = self._tick()
        self.collided = False
        return self._observe(image), {}

    def step(self, action):
        steer, accel = (float(a) for a in np.clip(action, -1.0, 1.0))
        control = carla.VehicleControl(
            steer=steer, throttle=max(accel, 0.0), brake=max(-accel, 0.0))

        total_reward = 0.0
        terminated = truncated = False
        for _ in range(self.action_repeat):
            self.vehicle.apply_control(control)
            image = self._tick()
            reward, terminated, truncated, info = self._evaluate(steer)
            total_reward += reward
            if terminated or truncated:
                break

        self.prev_steer = steer
        self.steps += 1
        truncated = truncated or (self.steps >= self.max_steps and not terminated)
        return self._observe(image), total_reward, terminated, truncated, info

    def close(self):
        self._destroy_actors()
        self.tm.set_synchronous_mode(False)
        self.world.apply_settings(self.original_settings)

    # ---------- internals ----------
    def _build_route(self, start):
        """Waypoints 1 m apart, picking a random branch at each junction."""
        route = [self.map.get_waypoint(start.location)]
        while len(route) < self.route_length:
            options = route[-1].next(1.0)
            if not options:
                break
            route.append(self.rng.choice(options))
        return route

    def _build_commands(self, route):
        commands = [FOLLOW] * len(route)
        i = 1
        while i < len(route):
            if not route[i].is_junction:
                i += 1
                continue
            j = i
            while j < len(route) - 1 and route[j].is_junction:
                j += 1
            turn = (route[j].transform.rotation.yaw
                    - route[i - 1].transform.rotation.yaw + 180) % 360 - 180
            command = RIGHT if turn > 30 else LEFT if turn < -30 else STRAIGHT
            for k in range(max(0, i - 15), j):  # announce 15 m early
                commands[k] = command
            i = j + 1
        return commands

    def _spawn_traffic(self):
        library = self.world.get_blueprint_library()
        cars = [bp for bp in library.filter("vehicle.*")
                if int(bp.get_attribute("number_of_wheels")) == 4]
        ego = self.route[0].transform.location
        points = [p for p in self.map.get_spawn_points()
                  if p.location.distance(ego) > 10.0]
        # half the traffic near the ego car, the rest anywhere
        points.sort(key=lambda p: p.location.distance(ego))
        near = points[:self.num_vehicles // 2]
        rest = points[len(near):]
        self.rng.shuffle(rest)
        chosen = (near + rest)[:self.num_vehicles]

        batch = [carla.command.SpawnActor(self.rng.choice(cars), p).then(
                     carla.command.SetAutopilot(
                         carla.command.FutureActor, True, self.tm_port))
                 for p in chosen]
        ids = [r.actor_id for r in self.client.apply_batch_sync(batch, False)
               if not r.error]
        self.world.tick()
        self.npcs = list(self.world.get_actors(ids))

    def car_ahead(self, distance=10.0):
        transform = self.vehicle.get_transform()
        forward = transform.get_forward_vector()
        for npc in self.npcs:
            loc = npc.get_location()
            dx = loc.x - transform.location.x
            dy = loc.y - transform.location.y
            along = dx * forward.x + dy * forward.y
            side = abs(dx * forward.y - dy * forward.x)
            if 0.0 < along < distance and side < 2.0:
                return True
        return False

    def red_light(self):
        return (self.vehicle.is_at_traffic_light() and
                self.vehicle.get_traffic_light_state() != carla.TrafficLightState.Green)

    def _observe(self, image):
        velocity = self.vehicle.get_velocity()
        vector = np.zeros(self.vector_dim, dtype=np.float32)
        vector[self.commands[self.route_idx]] = 1.0
        vector[4] = math.hypot(velocity.x, velocity.y) / 10.0
        vector[5] = float(self.red_light())
        return {"image": image, "vector": vector}

    def _spawn(self):
        library = self.world.get_blueprint_library()
        car_bp = library.find("vehicle.tesla.model3")
        points = self.map.get_spawn_points()
        self.rng.shuffle(points)
        for point in points:
            route = self._build_route(point)
            if len(route) < self.route_length:
                continue
            self.vehicle = self.world.try_spawn_actor(car_bp, point)
            if self.vehicle:
                self.route = route
                self.commands = self._build_commands(route)
                break
        if not self.vehicle:
            raise RuntimeError("No usable spawn point found")

        cam_bp = library.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(self.image_size))
        cam_bp.set_attribute("image_size_y", str(self.image_size))
        cam_bp.set_attribute("fov", "90")
        mount = carla.Transform(carla.Location(x=1.5, z=1.6))
        self.images = queue.Queue()
        self.camera = self.world.spawn_actor(cam_bp, mount, attach_to=self.vehicle)
        self.camera.listen(self.images.put)

        col_bp = library.find("sensor.other.collision")
        self.collision_sensor = self.world.spawn_actor(
            col_bp, carla.Transform(), attach_to=self.vehicle)
        self.collision_sensor.listen(lambda event: setattr(self, "collided", True))

    def _tick(self):
        frame = self.world.tick()
        image = self.images.get(timeout=10.0)
        while image.frame < frame:
            image = self.images.get(timeout=10.0)
        bgra = np.frombuffer(image.raw_data, dtype=np.uint8)
        bgra = bgra.reshape(self.image_size, self.image_size, 4)
        return bgra[:, :, 2::-1].transpose(2, 0, 1).copy()

    def _evaluate(self, steer):
        transform = self.vehicle.get_transform()
        loc = transform.location
        velocity = self.vehicle.get_velocity()
        speed = math.hypot(velocity.x, velocity.y)

        # nearest route point, searching only near the last one
        window = range(self.route_idx, min(self.route_idx + 10, len(self.route)))
        self.route_idx = min(
            window, key=lambda i: self.route[i].transform.location.distance(loc))
        wp = self.route[self.route_idx].transform
        lane_dir = wp.get_forward_vector()
        dx, dy = loc.x - wp.location.x, loc.y - wp.location.y
        offset = abs(dx * lane_dir.y - dy * lane_dir.x)  # metres from centre
        car_dir = transform.get_forward_vector()
        alignment = car_dir.x * lane_dir.x + car_dir.y * lane_dir.y

        v = velocity.x * lane_dir.x + velocity.y * lane_dir.y
        red = self.red_light()
        if red:
            progress = -speed / self.target_speed
        elif v <= self.target_speed:
            progress = v / self.target_speed
        else:
            progress = 1.0 - (v - self.target_speed) / self.target_speed
        centering = max(0.0, 1.0 - offset / 2.0)
        reward = (progress if red else progress * centering) - 0.05 * abs(steer - self.prev_steer)

        off_lane = offset > 2.0 or alignment < 0.0
        terminated = self.collided or off_lane
        if terminated:
            reward = -10.0

        waiting = red or self.car_ahead()
        self.slow_steps = self.slow_steps + 1 if speed < 0.5 and not waiting else 0
        route_done = self.route_idx >= len(self.route) - 3
        stuck = self.slow_steps >= 200  # 10 s at dt=0.05
        truncated = not terminated and (route_done or stuck)

        info = {"speed": speed, "offset": offset, "collision": self.collided, "red_light": red,
                "off_lane": off_lane, "route_done": route_done, "stuck": stuck}
        return reward, terminated, truncated, info

    def _destroy_actors(self):
        for sensor in (self.camera, self.collision_sensor):
            if sensor:
                sensor.stop()
                sensor.destroy()
        if self.vehicle:
            self.vehicle.destroy()
        if self.npcs:
            self.client.apply_batch(
                [carla.command.DestroyActor(npc) for npc in self.npcs])
            self.npcs = []
        self.vehicle = self.camera = self.collision_sensor = None