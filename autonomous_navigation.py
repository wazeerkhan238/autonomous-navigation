"""Autonomous navigation benchmark: A* planning, EKF localisation, Pure Pursuit /
Stanley tracking, obstacle yielding and GPS-outage tests (2D)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import heapq
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 20261022
CONTROLLERS = ("Pure Pursuit", "Stanley")
# settings were tuned on TUNING_SEEDS; results are reported on 20 different seeds
TUNING_SEEDS = (11, 29, 47, 3, 5, 7, 13, 17, 19, 23)
SEEDS = tuple(range(101, 121))

MAP_WIDTH_M = 81
MAP_HEIGHT_M = 61
START_M = np.array([5.0, 5.0])
GOAL_M = np.array([75.0, 55.0])


@dataclass(frozen=True)
class VehicleParameters:
    wheelbase_m: float = 2.70
    width_m: float = 1.85
    length_m: float = 4.50
    maximum_steering_deg: float = 30.0
    maximum_acceleration_m_s2: float = 2.0
    maximum_deceleration_m_s2: float = 4.5
    cruise_speed_m_s: float = 6.0
    dt_s: float = 0.10


@dataclass(frozen=True)
class SensorParameters:
    gps_standard_deviation_m: float = 1.50
    wheel_speed_standard_deviation_m_s: float = 0.12
    steering_standard_deviation_deg: float = 0.35
    gps_period_s: float = 1.0
    gps_dropout_start_s: float | None = None
    gps_dropout_end_s: float | None = None


@dataclass(frozen=True)
class Scenario:
    name: str
    sensors: SensorParameters
    dynamic_obstacle: bool = False
    description: str = ""


VEHICLE = VehicleParameters()
SCENARIOS = (
    Scenario(
        "nominal",
        SensorParameters(),
        description="Nominal sensor noise with static obstacles only.",
    ),
    Scenario(
        "crossing_obstacle",
        SensorParameters(),
        dynamic_obstacle=True,
        description="A moving obstacle crosses the planned path and forces a yield.",
    ),
    Scenario(
        "high_sensor_noise",
        SensorParameters(
            gps_standard_deviation_m=3.0,
            wheel_speed_standard_deviation_m_s=0.25,
            steering_standard_deviation_deg=0.75,
        ),
        description="GPS, wheel-speed and steering noise are approximately doubled.",
    ),
    Scenario(
        "gps_dropout",
        SensorParameters(gps_dropout_start_s=5.0, gps_dropout_end_s=18.0),
        description="GPS is unavailable for thirteen seconds while dead reckoning continues.",
    ),
)


def build_occupancy_grid() -> np.ndarray:
    grid = np.zeros((MAP_HEIGHT_M, MAP_WIDTH_M), dtype=bool)
    grid[10:27, 16:28] = True
    grid[29:52, 36:47] = True
    grid[5:32, 57:68] = True
    grid[43:49, 10:25] = True
    return grid


OCCUPANCY_GRID = build_occupancy_grid()
INFLATED_GRID = binary_dilation(OCCUPANCY_GRID, iterations=3)
NEIGHBOURS = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
)


def wrap_angle(angle_rad: float) -> float:
    return (angle_rad + np.pi) % (2.0 * np.pi) - np.pi


def astar(grid: np.ndarray, start_xy: np.ndarray, goal_xy: np.ndarray) -> np.ndarray:
    start = (int(round(start_xy[1])), int(round(start_xy[0])))
    goal = (int(round(goal_xy[1])), int(round(goal_xy[0])))
    if grid[start] or grid[goal]:
        raise ValueError("Start or goal lies inside an inflated obstacle")
    open_heap = [(0.0, start)]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score = {start: 0.0}
    closed: set[tuple[int, int]] = set()
    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal:
            cells = [current]
            while cells[-1] != start:
                cells.append(came_from[cells[-1]])
            cells.reverse()
            return np.asarray([(column, row) for row, column in cells], dtype=float)
        closed.add(current)
        row, column = current
        for d_row, d_column, move_cost in NEIGHBOURS:
            neighbour = (row + d_row, column + d_column)
            n_row, n_column = neighbour
            if not (0 <= n_row < grid.shape[0] and 0 <= n_column < grid.shape[1]):
                continue
            if grid[neighbour] or neighbour in closed:
                continue
            tentative = g_score[current] + move_cost
            if tentative < g_score.get(neighbour, np.inf):
                came_from[neighbour] = current
                g_score[neighbour] = tentative
                heuristic = math.hypot(goal[0] - n_row, goal[1] - n_column)
                heapq.heappush(open_heap, (tentative + heuristic, neighbour))
    raise RuntimeError("A* could not find a collision-free path")


def line_is_free(point_a: np.ndarray, point_b: np.ndarray, grid: np.ndarray) -> bool:
    distance = float(np.linalg.norm(point_b - point_a))
    points = np.linspace(point_a, point_b, max(int(math.ceil(distance / 0.20)), 2))
    columns = np.clip(np.rint(points[:, 0]).astype(int), 0, grid.shape[1] - 1)
    rows = np.clip(np.rint(points[:, 1]).astype(int), 0, grid.shape[0] - 1)
    return not grid[rows, columns].any()


def simplify_path(path_xy: np.ndarray, grid: np.ndarray) -> np.ndarray:
    simplified = [path_xy[0]]
    current_index = 0
    while current_index < len(path_xy) - 1:
        candidate = len(path_xy) - 1
        while candidate > current_index + 1:
            if line_is_free(path_xy[current_index], path_xy[candidate], grid):
                break
            candidate -= 1
        simplified.append(path_xy[candidate])
        current_index = candidate
    return np.asarray(simplified)


def densify_path(waypoints: np.ndarray, spacing_m: float = 0.30) -> np.ndarray:
    dense: list[np.ndarray] = []
    for start, end in zip(waypoints[:-1], waypoints[1:]):
        distance = float(np.linalg.norm(end - start))
        count = max(int(math.ceil(distance / spacing_m)), 2)
        dense.extend(np.linspace(start, end, count, endpoint=False))
    dense.append(waypoints[-1])
    return np.asarray(dense)


RAW_ASTAR_PATH = astar(INFLATED_GRID, START_M, GOAL_M)
SAFE_WAYPOINTS = simplify_path(RAW_ASTAR_PATH, INFLATED_GRID)
REFERENCE_PATH = densify_path(SAFE_WAYPOINTS)
PATH_HEADINGS = np.arctan2(
    np.gradient(REFERENCE_PATH[:, 1]), np.gradient(REFERENCE_PATH[:, 0])
)
PATH_LENGTH_M = float(np.linalg.norm(np.diff(REFERENCE_PATH, axis=0), axis=1).sum())
GOAL_PATH_INDEX = len(REFERENCE_PATH) - 1
# 9 m straight extension after the goal so the look-ahead point exists near the end
# (steering only, the vehicle still stops at the goal)
_RUNOUT_DIRECTION = REFERENCE_PATH[-1] - REFERENCE_PATH[-6]
_RUNOUT_DIRECTION = _RUNOUT_DIRECTION / np.linalg.norm(_RUNOUT_DIRECTION)
REFERENCE_PATH = np.vstack([
    REFERENCE_PATH,
    REFERENCE_PATH[-1] + np.outer(np.arange(1, 31) * 0.30, _RUNOUT_DIRECTION),
])
PATH_HEADINGS = np.arctan2(
    np.gradient(REFERENCE_PATH[:, 1]), np.gradient(REFERENCE_PATH[:, 0])
)
PATH_ARC_M = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(REFERENCE_PATH, axis=0), axis=1))])
GOAL_ARC_M = float(PATH_ARC_M[GOAL_PATH_INDEX])
GOAL_APPROACH_ZONE_M = 30.0
GOAL_STOP_DECELERATION_M_S2 = 1.5
UNCERTAINTY_SPEED_REFERENCE_M = 0.8  # position sigma (m) above which speed is reduced in proportion
MINIMUM_UNCERTAINTY_SPEED_FRACTION = 0.0


def nearest_path_index(
    position_xy: np.ndarray, path_xy: np.ndarray, start_index: int = 0, look_back: int = 8
) -> int:
    lower = max(0, start_index - look_back)
    upper = min(len(path_xy), start_index + 130)
    distances = np.linalg.norm(path_xy[lower:upper] - position_xy, axis=1)
    return lower + int(np.argmin(distances))


def target_speed_for_path(steering_rad: float, distance_to_goal_m: float) -> float:
    corner_factor = 1.0 / (1.0 + 2.2 * abs(steering_rad))
    corner_speed = VEHICLE.cruise_speed_m_s * corner_factor
    stopping_speed = math.sqrt(2.0 * 2.5 * max(distance_to_goal_m - 0.8, 0.0))
    return min(corner_speed, stopping_speed)


def pure_pursuit_control(
    state: np.ndarray, previous_index: int
) -> tuple[float, int, np.ndarray]:
    position = state[:2]
    nearest_index = nearest_path_index(position, REFERENCE_PATH, previous_index)
    lookahead_m = 3.0 + 0.30 * max(state[3], 0.0)
    target_index = nearest_index
    while target_index < len(REFERENCE_PATH) - 1:
        if np.linalg.norm(REFERENCE_PATH[target_index] - position) >= lookahead_m:
            break
        target_index += 1
    target = REFERENCE_PATH[target_index]
    alpha = wrap_angle(math.atan2(target[1] - state[1], target[0] - state[0]) - state[2])
    steering = math.atan2(2.0 * VEHICLE.wheelbase_m * math.sin(alpha), lookahead_m)
    limit = math.radians(VEHICLE.maximum_steering_deg)
    return float(np.clip(steering, -limit, limit)), nearest_index, target


def stanley_control(
    state: np.ndarray, previous_index: int
) -> tuple[float, int, np.ndarray]:
    front_axle = state[:2] + VEHICLE.wheelbase_m * np.array(
        [math.cos(state[2]), math.sin(state[2])]
    )
    nearest_index = nearest_path_index(front_axle, REFERENCE_PATH, previous_index)
    path_heading = float(PATH_HEADINGS[nearest_index])
    heading_error = wrap_angle(path_heading - state[2])
    delta = front_axle - REFERENCE_PATH[nearest_index]
    path_normal = np.array([-math.sin(path_heading), math.cos(path_heading)])
    signed_cross_track = float(delta @ path_normal)
    correction = math.atan2(-1.35 * signed_cross_track, max(state[3], 0.0) + 1.0)
    steering = heading_error + correction
    limit = math.radians(VEHICLE.maximum_steering_deg)
    target_index = min(nearest_index + 10, len(REFERENCE_PATH) - 1)
    return float(np.clip(steering, -limit, limit)), nearest_index, REFERENCE_PATH[target_index]


def bicycle_step(
    state: np.ndarray, steering_rad: float, acceleration_m_s2: float, dt_s: float
) -> np.ndarray:
    x_m, y_m, yaw_rad, speed_m_s = state
    speed_next = max(0.0, speed_m_s + acceleration_m_s2 * dt_s)
    average_speed = 0.5 * (speed_m_s + speed_next)
    yaw_next = wrap_angle(
        yaw_rad + average_speed / VEHICLE.wheelbase_m * math.tan(steering_rad) * dt_s
    )
    yaw_mid = wrap_angle(0.5 * (yaw_rad + yaw_next))
    return np.array(
        [
            x_m + average_speed * math.cos(yaw_mid) * dt_s,
            y_m + average_speed * math.sin(yaw_mid) * dt_s,
            yaw_next,
            speed_next,
        ],
        dtype=float,
    )


def ekf_predict(
    estimate: np.ndarray,
    covariance: np.ndarray,
    steering_measured_rad: float,
    acceleration_command_m_s2: float,
) -> tuple[np.ndarray, np.ndarray]:
    dt_s = VEHICLE.dt_s
    _, _, yaw_rad, speed_m_s = estimate
    predicted = bicycle_step(estimate, steering_measured_rad, acceleration_command_m_s2, dt_s)
    transition = np.eye(4)
    transition[0, 2] = -speed_m_s * math.sin(yaw_rad) * dt_s
    transition[0, 3] = math.cos(yaw_rad) * dt_s
    transition[1, 2] = speed_m_s * math.cos(yaw_rad) * dt_s
    transition[1, 3] = math.sin(yaw_rad) * dt_s
    transition[2, 3] = math.tan(steering_measured_rad) / VEHICLE.wheelbase_m * dt_s
    process_noise = np.diag([0.012, 0.012, math.radians(0.22) ** 2, 0.040])
    return predicted, transition @ covariance @ transition.T + process_noise


def measurement_update(
    state: np.ndarray,
    covariance: np.ndarray,
    measurement: np.ndarray,
    matrix: np.ndarray,
    noise: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    innovation = measurement - matrix @ state
    innovation_covariance = matrix @ covariance @ matrix.T + noise
    gain = covariance @ matrix.T @ np.linalg.inv(innovation_covariance)
    corrected = state + gain @ innovation
    corrected[2] = wrap_angle(corrected[2])
    identity = np.eye(len(state))
    corrected_covariance = (
        (identity - gain @ matrix) @ covariance @ (identity - gain @ matrix).T
        + gain @ noise @ gain.T
    )
    return corrected, corrected_covariance


def obstacle_position(time_s: float) -> np.ndarray:
    """Cross the route around the ego arrival time, then continue clear of it."""
    crossing_index = int(0.43 * GOAL_PATH_INDEX)
    center = REFERENCE_PATH[crossing_index]
    tangent = REFERENCE_PATH[crossing_index + 2] - REFERENCE_PATH[crossing_index - 2]
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    signed_offset_m = 11.0 - 1.05 * time_s
    return center + normal * signed_offset_m


def behavior_speed_cap(
    estimated_state: np.ndarray,
    dynamic_position: np.ndarray | None,
) -> tuple[float, str, float]:
    if dynamic_position is None:
        return VEHICLE.cruise_speed_m_s, "CRUISE", np.nan

    relative = dynamic_position - estimated_state[:2]
    distance = float(np.linalg.norm(relative))
    forward = np.array([math.cos(estimated_state[2]), math.sin(estimated_state[2])])
    lateral = np.array([-forward[1], forward[0]])
    ahead_m = float(relative @ forward)
    lateral_m = abs(float(relative @ lateral))
    if -1.0 < ahead_m < 15.0 and lateral_m < 5.5 and distance < 13.0:
        safe_gap_m = 5.2
        cap = max(0.0, 0.60 * (distance - safe_gap_m))
        if distance < 6.0:
            cap = 0.0
        return min(VEHICLE.cruise_speed_m_s, cap), "YIELD", distance
    return VEHICLE.cruise_speed_m_s, "CRUISE", distance


def gps_available(time_s: float, sensors: SensorParameters) -> bool:
    if sensors.gps_dropout_start_s is None or sensors.gps_dropout_end_s is None:
        return True
    return not (sensors.gps_dropout_start_s <= time_s <= sensors.gps_dropout_end_s)


def run_simulation(controller: str, scenario: Scenario, seed: int) -> tuple[dict, pd.DataFrame]:
    if controller not in CONTROLLERS:
        raise ValueError(f"Unknown controller: {controller}")
    rng = np.random.default_rng(seed)
    initial_heading = float(PATH_HEADINGS[0])
    true_state = np.array([*START_M, initial_heading, 0.0], dtype=float)
    estimated_state = np.array(
        [START_M[0] + 1.0, START_M[1] - 1.0, initial_heading + math.radians(4.0), 0.0]
    )
    covariance = np.diag([4.0, 4.0, math.radians(8.0) ** 2, 0.64])
    wheel_h = np.array([[0.0, 0.0, 0.0, 1.0]])
    wheel_r = np.array([[scenario.sensors.wheel_speed_standard_deviation_m_s**2]])
    gps_h = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    gps_r = np.eye(2) * scenario.sensors.gps_standard_deviation_m**2
    gps_steps = max(int(round(scenario.sensors.gps_period_s / VEHICLE.dt_s)), 1)

    records: list[dict] = []
    path_index = 0
    progress_index = 0
    previous_acceleration = 0.0
    previous_behavior = "CRUISE"
    behavior_transitions = 0
    static_collision_events = 0
    dynamic_collision_events = 0
    inside_static_last = False
    inside_dynamic_last = False
    terminal_stop_latched = False
    near_goal_confirmation_steps = 0
    last_gps_time_s = 0.0

    for step in range(2600):
        time_s = step * VEHICLE.dt_s
        if controller == "Pure Pursuit":
            steering, path_index, target = pure_pursuit_control(estimated_state, path_index)
        else:
            steering, path_index, target = stanley_control(estimated_state, path_index)

        dynamic_position = obstacle_position(time_s) if scenario.dynamic_obstacle else None
        speed_cap, behavior, obstacle_distance = behavior_speed_cap(
            estimated_state, dynamic_position
        )
        distance_to_goal = float(np.linalg.norm(estimated_state[:2] - GOAL_M))
        # goal approach: keep path-tracker steering and stop on distance left along the path;
        # wide look-back so progress can move back when GPS returns after drifting ahead
        progress_index = nearest_path_index(estimated_state[:2], REFERENCE_PATH, progress_index, look_back=80)
        remaining_along_path_m = GOAL_ARC_M - float(PATH_ARC_M[progress_index])
        gps_fresh = time_s - last_gps_time_s <= 1.2
        stopping_profile_active = False
        if remaining_along_path_m < GOAL_APPROACH_ZONE_M:
            behavior = "GOAL_STOP"
            stop_now = remaining_along_path_m <= 0.4 or (distance_to_goal < 0.8 and gps_fresh)
            if stop_now:
                near_goal_confirmation_steps += 1
            else:
                near_goal_confirmation_steps = max(0, near_goal_confirmation_steps - 2)
            if near_goal_confirmation_steps >= 5:
                terminal_stop_latched = True
            # release the stop if fresh GPS shows we are still short of the goal
            if terminal_stop_latched and gps_fresh and distance_to_goal > 2.0 and remaining_along_path_m > 1.5:
                terminal_stop_latched = False
                near_goal_confirmation_steps = 0
            terminal_speed_cap = (
                0.0
                if terminal_stop_latched
                else math.sqrt(2.0 * GOAL_STOP_DECELERATION_M_S2 * max(remaining_along_path_m - 0.4, 0.0))
            )
            stopping_profile_active = terminal_speed_cap <= speed_cap
            speed_cap = min(speed_cap, terminal_speed_cap)
        # slow down when EKF position uncertainty grows (GPS loss)
        position_sigma_m = math.sqrt(max(covariance[0, 0] + covariance[1, 1], 0.0))
        uncertainty_fraction = float(np.clip(
            UNCERTAINTY_SPEED_REFERENCE_M / max(position_sigma_m, 1e-6),
            MINIMUM_UNCERTAINTY_SPEED_FRACTION, 1.0,
        ))
        speed_cap = min(speed_cap, VEHICLE.cruise_speed_m_s * uncertainty_fraction)
        curvature_speed = target_speed_for_path(steering, remaining_along_path_m + 0.8)
        target_speed = min(curvature_speed, speed_cap)
        feedback_acceleration = 1.30 * (target_speed - estimated_state[3])
        if stopping_profile_active and not terminal_stop_latched:
            # deceleration needed to stop at the goal (avoids overshoot from speed lag)
            stopping_distance_m = max(remaining_along_path_m - 0.4, 0.1)
            required = -max(estimated_state[3], 0.0) ** 2 / (2.0 * stopping_distance_m)
            feedback_acceleration = min(feedback_acceleration, required)
        acceleration = float(
            np.clip(
                feedback_acceleration,
                -VEHICLE.maximum_deceleration_m_s2,
                VEHICLE.maximum_acceleration_m_s2,
            )
        )
        if behavior == "YIELD" and not np.isnan(obstacle_distance) and obstacle_distance < 4.2:
            acceleration = -VEHICLE.maximum_deceleration_m_s2

        if behavior != previous_behavior:
            behavior_transitions += 1
            previous_behavior = behavior

        applied_steering = steering + rng.normal(0.0, math.radians(0.10))
        applied_acceleration = acceleration + rng.normal(0.0, 0.035)
        true_state = bicycle_step(
            true_state, applied_steering, applied_acceleration, VEHICLE.dt_s
        )

        steering_measured = steering + rng.normal(
            0.0, math.radians(scenario.sensors.steering_standard_deviation_deg)
        )
        wheel_measured = true_state[3] + rng.normal(
            0.0, scenario.sensors.wheel_speed_standard_deviation_m_s
        )
        estimated_state, covariance = ekf_predict(
            estimated_state, covariance, steering_measured, acceleration
        )
        estimated_state, covariance = measurement_update(
            estimated_state, covariance, np.array([wheel_measured]), wheel_h, wheel_r
        )

        gps_x_m = np.nan
        gps_y_m = np.nan
        if step % gps_steps == 0 and gps_available(time_s, scenario.sensors):
            gps = true_state[:2] + rng.normal(
                0.0, scenario.sensors.gps_standard_deviation_m, size=2
            )
            gps_x_m, gps_y_m = gps
            last_gps_time_s = time_s
            estimated_state, covariance = measurement_update(
                estimated_state, covariance, gps, gps_h, gps_r
            )

        nearest_true = nearest_path_index(true_state[:2], REFERENCE_PATH, path_index)
        cross_track_error = float(
            np.linalg.norm(true_state[:2] - REFERENCE_PATH[nearest_true])
        )
        column = int(np.clip(round(true_state[0]), 0, OCCUPANCY_GRID.shape[1] - 1))
        row = int(np.clip(round(true_state[1]), 0, OCCUPANCY_GRID.shape[0] - 1))
        inside_static = bool(OCCUPANCY_GRID[row, column])
        if inside_static and not inside_static_last:
            static_collision_events += 1
        inside_static_last = inside_static

        dynamic_clearance = np.nan
        inside_dynamic = False
        if dynamic_position is not None:
            dynamic_clearance = float(np.linalg.norm(true_state[:2] - dynamic_position))
            inside_dynamic = dynamic_clearance < 2.45
            if inside_dynamic and not inside_dynamic_last:
                dynamic_collision_events += 1
        inside_dynamic_last = inside_dynamic

        position_error = float(np.linalg.norm(estimated_state[:2] - true_state[:2]))
        jerk = (acceleration - previous_acceleration) / VEHICLE.dt_s
        previous_acceleration = acceleration
        records.append(
            {
                "controller": controller,
                "scenario": scenario.name,
                "seed": seed,
                "time_s": time_s,
                "true_x_m": true_state[0],
                "true_y_m": true_state[1],
                "true_yaw_rad": true_state[2],
                "true_speed_m_s": true_state[3],
                "estimated_x_m": estimated_state[0],
                "estimated_y_m": estimated_state[1],
                "estimated_speed_m_s": estimated_state[3],
                "gps_x_m": gps_x_m,
                "gps_y_m": gps_y_m,
                "target_x_m": target[0],
                "target_y_m": target[1],
                "steering_command_deg": math.degrees(steering),
                "acceleration_command_m_s2": acceleration,
                "jerk_m_s3": jerk,
                "cross_track_error_m": cross_track_error,
                "position_estimation_error_m": position_error,
                "behavior_state": behavior,
                "dynamic_obstacle_x_m": np.nan if dynamic_position is None else dynamic_position[0],
                "dynamic_obstacle_y_m": np.nan if dynamic_position is None else dynamic_position[1],
                "dynamic_clearance_m": dynamic_clearance,
                "static_collision": inside_static,
                "dynamic_collision": inside_dynamic,
            }
        )
        goal_error = float(np.linalg.norm(true_state[:2] - GOAL_M))
        if goal_error < 1.50 and true_state[3] < 0.65:
            break

    trace = pd.DataFrame(records)
    gps_rows = trace["gps_x_m"].notna()
    gps_error = np.linalg.norm(
        trace.loc[gps_rows, ["gps_x_m", "gps_y_m"]].to_numpy()
        - trace.loc[gps_rows, ["true_x_m", "true_y_m"]].to_numpy(),
        axis=1,
    )
    travelled_distance = float(
        np.linalg.norm(
            np.diff(trace[["true_x_m", "true_y_m"]].to_numpy(), axis=0), axis=1
        ).sum()
    )
    goal_error = float(np.linalg.norm(true_state[:2] - GOAL_M))
    collision_count = static_collision_events + dynamic_collision_events
    tracking_rows = trace["behavior_state"].ne("GOAL_STOP")
    if not tracking_rows.any():
        tracking_rows = pd.Series(True, index=trace.index)
    min_clearance = (
        float(trace["dynamic_clearance_m"].min())
        if trace["dynamic_clearance_m"].notna().any()
        else np.nan
    )
    metrics = {
        "controller": controller,
        "scenario": scenario.name,
        "seed": seed,
        "success": bool(goal_error < 1.50 and collision_count == 0),
        "goal_reached": bool(goal_error < 1.50),
        "collision_count": collision_count,
        "static_collision_count": static_collision_events,
        "dynamic_collision_count": dynamic_collision_events,
        "travel_time_s": float(trace["time_s"].iloc[-1]),
        "planned_path_length_m": PATH_LENGTH_M,
        "travelled_distance_m": travelled_distance,
        "goal_error_m": goal_error,
        "cross_track_rmse_m": float(
            np.sqrt(np.mean(trace.loc[tracking_rows, "cross_track_error_m"] ** 2))
        ),
        "cross_track_max_m": float(trace.loc[tracking_rows, "cross_track_error_m"].max()),
        "ekf_position_rmse_m": float(
            np.sqrt(np.mean(trace["position_estimation_error_m"] ** 2))
        ),
        "raw_gps_position_rmse_m": float(np.sqrt(np.mean(gps_error**2))),
        "mean_absolute_jerk_m_s3": float(np.mean(np.abs(trace["jerk_m_s3"]))),
        "maximum_steering_deg": float(trace["steering_command_deg"].abs().max()),
        "yield_time_s": float((trace["behavior_state"] == "YIELD").sum() * VEHICLE.dt_s),
        "behavior_transitions": behavior_transitions,
        "minimum_dynamic_clearance_m": min_clearance,
        "gps_measurements_received": int(gps_rows.sum()),
    }
    return metrics, trace


def run_benchmark() -> tuple[pd.DataFrame, pd.DataFrame]:
    run_rows: list[dict] = []
    traces: list[pd.DataFrame] = []
    for scenario in SCENARIOS:
        for controller in CONTROLLERS:
            for seed in SEEDS:
                print(f"Running {scenario.name:20s} | {controller:12s} | seed {seed}")
                metrics, trace = run_simulation(controller, scenario, seed)
                run_rows.append(metrics)
                traces.append(trace)
    return pd.DataFrame(run_rows), pd.concat(traces, ignore_index=True)


def make_figures(run_metrics: pd.DataFrame, traces: pd.DataFrame) -> None:
    colors = {"Pure Pursuit": "#2563eb", "Stanley": "#ea580c"}
    representative = traces.loc[traces["seed"].eq(SEEDS[0])]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].imshow(
        OCCUPANCY_GRID,
        origin="lower",
        extent=[0, MAP_WIDTH_M - 1, 0, MAP_HEIGHT_M - 1],
        cmap="Greys",
        alpha=0.72,
    )
    axes[0].plot(REFERENCE_PATH[: GOAL_PATH_INDEX + 1, 0], REFERENCE_PATH[: GOAL_PATH_INDEX + 1, 1], "k--", lw=1.7, label="A* reference")
    nominal = representative.loc[representative["scenario"].eq("nominal")]
    for controller, group in nominal.groupby("controller"):
        axes[0].plot(group["true_x_m"], group["true_y_m"], color=colors[controller], label=controller)
    axes[0].scatter(*START_M, color="limegreen", edgecolor="black", s=75, label="Start")
    axes[0].scatter(*GOAL_M, color="red", edgecolor="black", marker="*", s=160, label="Goal")
    axes[0].set(title="Global Plan and Closed-Loop Tracking", xlabel="x (m)", ylabel="y (m)")
    axes[0].axis("equal")
    axes[0].legend(fontsize=8)

    for controller, group in nominal.groupby("controller"):
        axes[1].plot(group["time_s"], group["cross_track_error_m"], color=colors[controller], label=controller)
    axes[1].set(title="Nominal Path-Tracking Error", xlabel="Time (s)", ylabel="Cross-track error (m)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "planning_and_controller_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    crossing = representative.loc[representative["scenario"].eq("crossing_obstacle")]
    axes[0].imshow(
        OCCUPANCY_GRID,
        origin="lower",
        extent=[0, MAP_WIDTH_M - 1, 0, MAP_HEIGHT_M - 1],
        cmap="Greys",
        alpha=0.55,
    )
    axes[0].plot(REFERENCE_PATH[: GOAL_PATH_INDEX + 1, 0], REFERENCE_PATH[: GOAL_PATH_INDEX + 1, 1], "k--", lw=1.2, label="Reference")
    for controller, group in crossing.groupby("controller"):
        axes[0].plot(group["true_x_m"], group["true_y_m"], color=colors[controller], label=controller)
    obstacle_track = crossing.loc[crossing["controller"].eq("Pure Pursuit")]
    axes[0].plot(
        obstacle_track["dynamic_obstacle_x_m"], obstacle_track["dynamic_obstacle_y_m"],
        color="#7c3aed", linestyle=":", linewidth=2.0, label="Moving obstacle",
    )
    axes[0].set(title="Crossing-Obstacle Scenario", xlabel="x (m)", ylabel="y (m)")
    axes[0].axis("equal")
    axes[0].legend(fontsize=8)

    for controller, group in crossing.groupby("controller"):
        axes[1].plot(group["time_s"], group["true_speed_m_s"] * 3.6, color=colors[controller], label=controller)
        yield_rows = group["behavior_state"].eq("YIELD")
        axes[1].fill_between(group["time_s"], 0, 1, where=yield_rows, transform=axes[1].get_xaxis_transform(), color=colors[controller], alpha=0.10)
    axes[1].set(title="Yield Behaviour and Speed Response", xlabel="Time (s)", ylabel="Speed (km/h)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "dynamic_obstacle_behavior.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sensor_summary = (
        run_metrics.groupby(["scenario", "controller"], as_index=False)
        .agg(ekf_rmse=("ekf_position_rmse_m", "mean"), gps_rmse=("raw_gps_position_rmse_m", "mean"))
    )
    labels = [f"{row.scenario}\n{row.controller}" for row in sensor_summary.itertuples()]
    x_positions = np.arange(len(labels))
    axes[0].bar(x_positions - 0.18, sensor_summary["gps_rmse"], width=0.36, label="Raw GPS")
    axes[0].bar(x_positions + 0.18, sensor_summary["ekf_rmse"], width=0.36, label="EKF")
    axes[0].set_xticks(x_positions, labels, rotation=35, ha="right")
    axes[0].set(title="Position Estimation Robustness", ylabel="RMSE (m)")
    axes[0].legend()

    benchmark = (
        run_metrics.groupby(["scenario", "controller"], as_index=False)
        .agg(success_rate=("success", "mean"), tracking_rmse=("cross_track_rmse_m", "mean"))
    )
    for controller, group in benchmark.groupby("controller"):
        axes[1].plot(group["scenario"], group["tracking_rmse"], marker="o", color=colors[controller], label=controller)
    axes[1].set(title="Tracking Across Stress Scenarios", ylabel="Cross-track RMSE (m)", xlabel="Scenario")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "robustness_benchmark.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    run_metrics, traces = run_benchmark()
    scenario_summary = (
        run_metrics.groupby(["scenario", "controller"], as_index=False)
        .agg(
            runs=("success", "size"),
            success_rate=("success", "mean"),
            collision_rate=("collision_count", lambda values: float(np.mean(np.asarray(values) > 0))),
            travel_time_mean_s=("travel_time_s", "mean"),
            travel_time_std_s=("travel_time_s", "std"),
            cross_track_rmse_mean_m=("cross_track_rmse_m", "mean"),
            cross_track_rmse_std_m=("cross_track_rmse_m", "std"),
            ekf_position_rmse_mean_m=("ekf_position_rmse_m", "mean"),
            raw_gps_position_rmse_mean_m=("raw_gps_position_rmse_m", "mean"),
            mean_absolute_jerk_m_s3=("mean_absolute_jerk_m_s3", "mean"),
            minimum_dynamic_clearance_m=("minimum_dynamic_clearance_m", "min"),
            yield_time_mean_s=("yield_time_s", "mean"),
        )
    )

    run_metrics.to_csv(OUTPUT_DIR / "run_metrics.csv", index=False)
    scenario_summary.to_csv(OUTPUT_DIR / "scenario_controller_summary.csv", index=False)
    traces.to_csv(OUTPUT_DIR / "navigation_timeseries_all_runs.csv", index=False)
    pd.DataFrame(REFERENCE_PATH[: GOAL_PATH_INDEX + 1], columns=["x_m", "y_m"]).to_csv(
        OUTPUT_DIR / "planned_path.csv", index=False
    )
    make_figures(run_metrics, traces)

    overall = (
        run_metrics.groupby("controller", as_index=False)
        .agg(
            success_rate=("success", "mean"),
            collision_count=("collision_count", "sum"),
            cross_track_rmse_mean_m=("cross_track_rmse_m", "mean"),
            travel_time_mean_s=("travel_time_s", "mean"),
            ekf_position_rmse_mean_m=("ekf_position_rmse_m", "mean"),
        )
    )
    summary = {
        "route": {
            "planned_length_m": PATH_LENGTH_M,
            "start_m": START_M.tolist(),
            "goal_m": GOAL_M.tolist(),
            "static_obstacle_regions": 4,
        },
        "benchmark": {
            "controllers": list(CONTROLLERS),
            "scenarios": [asdict(scenario) for scenario in SCENARIOS],
            "random_seeds": list(SEEDS),
            "total_runs": int(len(run_metrics)),
            "overall_success_rate": float(run_metrics["success"].mean()),
            "total_collision_events": int(run_metrics["collision_count"].sum()),
            "controller_summary": overall.to_dict(orient="records"),
        },
        "tuning_seeds": list(TUNING_SEEDS),
        "scenario_success_rates": {
            scenario: float(run_metrics.loc[run_metrics["scenario"].eq(scenario), "success"].mean())
            for scenario in run_metrics["scenario"].unique()
        },
        "checks": {
            "zero_collisions_all_runs": bool(run_metrics["collision_count"].eq(0).all()),
            "nominal_success_rate": float(run_metrics.loc[run_metrics["scenario"].eq("nominal"), "success"].mean()),
            "nominal_and_crossing_tracking_rmse_below_2m": bool(
                run_metrics.loc[
                    run_metrics["scenario"].isin(["nominal", "crossing_obstacle"]),
                    "cross_track_rmse_m",
                ].lt(2.0).all()
            ),
            "ekf_better_than_raw_gps_without_dropout_fraction": float(
                (
                    run_metrics.loc[run_metrics["scenario"].ne("gps_dropout"), "ekf_position_rmse_m"].to_numpy()
                    < run_metrics.loc[run_metrics["scenario"].ne("gps_dropout"), "raw_gps_position_rmse_m"].to_numpy()
                ).mean()
            ),
            "dynamic_scenarios_triggered_yield": bool(
                run_metrics.loc[run_metrics["scenario"].eq("crossing_obstacle"), "yield_time_s"].gt(0).all()
            ),
            "failed_runs": int((~run_metrics["success"]).sum()),
        },
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    assert len(run_metrics) == len(SCENARIOS) * len(CONTROLLERS) * len(SEEDS)
    assert not set(SEEDS) & set(TUNING_SEEDS)
    assert summary["checks"]["zero_collisions_all_runs"]
    assert summary["checks"]["nominal_and_crossing_tracking_rmse_below_2m"]
    assert summary["checks"]["dynamic_scenarios_triggered_yield"]
    print("\nAll runs finished.")
    print(scenario_summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

