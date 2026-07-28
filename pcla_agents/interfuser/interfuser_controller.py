import numpy as np
from collections import deque
from render import render, render_self_car, find_peak_box


class PIDController(object):
    def __init__(self, K_P=1.0, K_I=0.0, K_D=0.0, n=20):
        self._K_P = K_P
        self._K_I = K_I
        self._K_D = K_D

        self._window = deque([0 for _ in range(n)], maxlen=n)
        self._max = 0.0
        self._min = 0.0

    def step(self, error):
        self._window.append(error)
        self._max = max(self._max, abs(error))
        self._min = -abs(self._max)

        if len(self._window) >= 2:
            integral = np.mean(self._window)
            derivative = self._window[-1] - self._window[-2]
        else:
            integral = 0.0
            derivative = 0.0

        return self._K_P * error + self._K_I * integral + self._K_D * derivative


def downsample_waypoints(waypoints, precision=0.2):
    downsampled_waypoints = []
    downsampled_waypoints.append(np.array([0, 0]))
    last_waypoint = np.array([0.0, 0.0])

    for i in range(10):
        now_waypoint = waypoints[i]
        dis = np.linalg.norm(now_waypoint - last_waypoint)

        if dis > precision:
            interval = int(dis / precision)
            move_vector = (now_waypoint - last_waypoint) / (interval + 1)

            for j in range(interval):
                downsampled_waypoints.append(
                    last_waypoint + move_vector * (j + 1)
                )

        downsampled_waypoints.append(now_waypoint)
        last_waypoint = now_waypoint

    return downsampled_waypoints


def collision_detections(map1, map2, threshold=0.04):
    assert map1.shape == map2.shape

    overlap_map = (map1 > 0.01) & (map2 > 0.01)
    ratio = float(np.sum(overlap_map)) / np.sum(map2 > 0)
    ratio2 = float(np.sum(overlap_map)) / np.sum(map1 > 0)

    if ratio < threshold:
        return True
    else:
        return False


def get_max_safe_distance(
    meta_data,
    downsampled_waypoints,
    t,
    collision_buffer,
    threshold,
):
    surround_map = render(
        meta_data.reshape(20, 20, 7),
        t=t,
    )[0][:100, 40:140]

    if np.sum(surround_map) < 1:
        return np.linalg.norm(downsampled_waypoints[-3])

    hero_bounding_box = np.array([2.45, 1.0]) + collision_buffer
    safe_distance = 0.0

    for i in range(len(downsampled_waypoints) - 2):
        aim = (
            downsampled_waypoints[i + 1]
            + downsampled_waypoints[i + 2]
        ) / 2.0

        loc = downsampled_waypoints[i]
        ori = aim - loc

        self_car_map = render_self_car(
            loc=loc,
            ori=ori,
            box=hero_bounding_box,
        )[:100, 40:140]

        if collision_detections(
            surround_map,
            self_car_map,
            threshold,
        ) is False:
            break

        safe_distance = max(safe_distance, np.linalg.norm(loc))

    return safe_distance


def _uppaal_trunc_div(value, divisor):
    return int(value / divisor)


def get_uppaal_distances(
    distance,
    ego_speed,
    front_speed,
    vehicle_buffer=2.0,
):
    distance_level = int(round(float(distance) * 1000.0))
    speed_level = int(round(float(ego_speed) * 100.0))
    front_speed_level = int(round(float(front_speed) * 100.0))

    rel_speed_level = front_speed_level - speed_level

    pred_d0_level = distance_level
    pred_d05_level = distance_level + rel_speed_level * 5
    pred_d075_level = (
        distance_level
        + _uppaal_trunc_div(rel_speed_level * 15, 2)
    )
    pred_d1_level = distance_level + rel_speed_level * 10
    pred_d15_level = distance_level + rel_speed_level * 15
    pred_d2_level = distance_level + rel_speed_level * 20

    pred_d0_level = max(0, pred_d0_level)
    pred_d05_level = max(0, pred_d05_level)
    pred_d075_level = max(0, pred_d075_level)
    pred_d1_level = max(0, pred_d1_level)
    pred_d15_level = max(0, pred_d15_level)
    pred_d2_level = max(0, pred_d2_level)

    d0_level = pred_d0_level

    d05_level = pred_d0_level
    if pred_d05_level < d05_level:
        d05_level = pred_d05_level
    if pred_d075_level < d05_level:
        d05_level = pred_d075_level

    d1_level = d05_level
    if pred_d075_level < d1_level:
        d1_level = pred_d075_level
    if pred_d15_level < d1_level:
        d1_level = pred_d15_level
    if pred_d2_level < d1_level:
        d1_level = pred_d2_level

    vehicle_buffer_level = int(round(vehicle_buffer * 1000.0))

    d0_level = max(0, d0_level - vehicle_buffer_level)
    d05_level = max(0, d05_level - vehicle_buffer_level)
    d1_level = max(0, d1_level - vehicle_buffer_level)

    d_0 = d0_level / 1000.0
    d_05 = d05_level / 1000.0
    d_1 = d1_level / 1000.0

    return d_0, d_05, d_1


class InterfuserController(object):
    def __init__(self, config):
        self.turn_controller = PIDController(
            K_P=config.turn_KP,
            K_I=config.turn_KI,
            K_D=config.turn_KD,
            n=config.turn_n,
        )
        self.speed_controller = PIDController(
            K_P=config.speed_KP,
            K_I=config.speed_KI,
            K_D=config.speed_KD,
            n=config.speed_n,
        )
        self.collision_buffer = np.array(config.collision_buffer)
        self.config = config
        self.detect_threshold = config.detect_threshold
        self.stop_steps = 0
        self.forced_forward_steps = 0

        self.red_light_steps = 0
        self.block_red_light = 0

        self.in_stop_sign_effect = False
        self.block_stop_sign_distance = 0
        self.stop_sign_trigger_times = 0

    def run_step(
        self,
        speed,
        waypoints,
        junction,
        traffic_light_state,
        stop_sign,
        meta_data,
        front_distance,
        front_speed,
    ):
        if speed < 0.2:
            self.stop_steps += 1
        else:
            self.stop_steps = max(0, self.stop_steps - 10)

        if speed < 0.06 and self.in_stop_sign_effect:
            self.in_stop_sign_effect = False

        if junction < 0.3:
            self.stop_sign_trigger_times = 0

        if traffic_light_state > 0.7:
            self.red_light_steps += 1
        else:
            self.red_light_steps = 0

        if self.red_light_steps > 1000:
            self.block_red_light = 80
            self.red_light_steps = 0

        if self.block_red_light > 0:
            self.block_red_light -= 1
            traffic_light_state = 0.01

        if stop_sign < 0.6 and self.block_stop_sign_distance < 0.1:
            self.in_stop_sign_effect = True
            self.block_stop_sign_distance = 2.0
            self.stop_sign_trigger_times = 3

        self.block_stop_sign_distance = max(
            0,
            self.block_stop_sign_distance - 0.05 * speed,
        )

        if self.block_stop_sign_distance < 0.1:
            if self.stop_sign_trigger_times > 0:
                self.block_stop_sign_distance = 2.0
                self.stop_sign_trigger_times -= 1
                self.in_stop_sign_effect = True

        aim = (waypoints[1] + waypoints[0]) / 2.0
        aim[1] *= -1

        angle = np.degrees(
            np.pi / 2 - np.arctan2(aim[1], aim[0])
        ) / 90

        if speed < 0.01:
            angle = 0

        steer = self.turn_controller.step(angle)
        steer = np.clip(steer, -1.0, 1.0)

        brake = False

        # Only this block replaces the original d0/d05/d1 calculation.
        d_0, d_05, d_1 = get_uppaal_distances(
            distance=front_distance,
            ego_speed=speed,
            front_speed=front_speed,
            vehicle_buffer=2.0,
        )

        safe_dis = min(d_05, d_1)

        if d_0 < max(3, speed):
            brake = True
            desired_speed = 0.0
        else:
            desired_speed = max(
                0,
                min(
                    4 * d_05 - speed - max(0, speed - 2.5),
                    self.config.max_speed,
                    2 * d_1 - 0.5 * speed - max(0, speed - 2.5),
                ),
            )

            if junction > 0.0 and traffic_light_state > 0.3:
                brake = True
                desired_speed = 0.0

        desired_speed = desired_speed if brake is False else 0.0

        delta = np.clip(
            desired_speed - speed,
            0.0,
            self.config.clip_delta,
        )

        throttle = self.speed_controller.step(delta)
        throttle = np.clip(
            throttle,
            0.0,
            self.config.max_throttle,
        )

        if speed > desired_speed * self.config.brake_ratio:
            brake = True

        meta_info_1 = "speed: %.2f, target_speed: %.2f" % (
            speed,
            desired_speed,
        )

        meta_info_2 = (
            "on_road_prob: %.2f, red_light_prob: %.2f, "
            "stop_sign_prob: %.2f"
            % (
                junction,
                traffic_light_state,
                1 - stop_sign,
            )
        )

        meta_info_3 = (
            "stop_steps:%d, block_stop_sign_distance:%.1f"
            % (
                self.stop_steps,
                self.block_stop_sign_distance,
            )
        )

        if self.stop_steps > 1200:
            self.forced_forward_steps = 12
            self.stop_steps = 0

        if self.forced_forward_steps > 0:
            throttle = 0.8
            brake = False
            self.forced_forward_steps -= 1

        if self.in_stop_sign_effect:
            throttle = 0
            brake = True

        return steer, throttle, brake, (meta_info_1, meta_info_2, meta_info_3, desired_speed, safe_dis)
