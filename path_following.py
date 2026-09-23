from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation as R


@dataclass
class TangentialCommand:
    delta_forward: float
    delta_lateral: float
    target_index: int
    target_point_world: np.ndarray
    tangential_distance: float
    switched: bool = False
    path_finished: bool = False
    completed_laps: int = 0


def build_horizontal_circle_waypoints(
    center_xy, radius, z_height, num_points, start_angle_rad=0.0
):
    """Return evenly spaced 3D waypoints on a horizontal circle."""
    num_points = int(max(3, num_points))
    center_xy = np.asarray(center_xy, dtype=np.float64).reshape(2)
    angles = start_angle_rad + np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=False)
    points = np.zeros((num_points, 3), dtype=np.float64)
    points[:, 0] = center_xy[0] + float(radius) * np.cos(angles)
    points[:, 1] = center_xy[1] + float(radius) * np.sin(angles)
    points[:, 2] = float(z_height)
    return points


class ConstantSpeedWaypointFollower:
    """Follow a closed waypoint path with tangential local commands only.

    The caller provides the current world position/orientation each step.
    The follower projects the vector to the active waypoint into the sensor
    local frame, discards the local-normal component, and returns constant-step
    local forward/lateral commands.
    """

    def __init__(
        self, waypoints_world, step_size_m, switch_distance_m=None, closed=True
    ):
        points = np.asarray(waypoints_world, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"waypoints must have shape [N,3], got {points.shape}")
        if len(points) < 2:
            raise ValueError("at least two waypoints are required")
        self.waypoints_world = points
        self.step_size_m = float(step_size_m)
        if self.step_size_m <= 0.0:
            raise ValueError("step_size_m must be positive")
        self.switch_distance_m = (
            2.0 * self.step_size_m
            if switch_distance_m is None
            else float(switch_distance_m)
        )
        self.closed = bool(closed)
        self.target_index = 0
        self.start_target_index = 0
        self.waypoints_advanced = 0
        self.completed_laps = 0
        self.path_finished = False

    def reset(self, start_index=0):
        self.target_index = int(start_index) % len(self.waypoints_world)
        self.start_target_index = self.target_index
        self.waypoints_advanced = 0
        self.completed_laps = 0
        self.path_finished = False

    def set_target_to_nearest(self, current_pos_world, advance=True):
        current_pos_world = np.asarray(current_pos_world, dtype=np.float64).reshape(3)
        dists = np.linalg.norm(
            self.waypoints_world - current_pos_world[None, :], axis=1
        )
        nearest = int(np.argmin(dists))
        if advance:
            nearest = self._next_index(nearest)
        self.reset(nearest)
        return self.target_index

    def current_target(self):
        return self.waypoints_world[self.target_index]

    def compute_command(self, current_pos_world, current_quat_world):
        current_pos_world = np.asarray(current_pos_world, dtype=np.float64).reshape(3)
        rot_world_from_local = R.from_quat(
            np.asarray(current_quat_world, dtype=np.float64)
        )
        switched = False
        target = self.current_target()
        if self.path_finished:
            return TangentialCommand(
                delta_forward=0.0,
                delta_lateral=0.0,
                target_index=int(self.target_index),
                target_point_world=np.array(target, dtype=np.float64),
                tangential_distance=0.0,
                switched=False,
                path_finished=True,
                completed_laps=int(self.completed_laps),
            )
        target_vec_world = target - current_pos_world
        target_vec_local = rot_world_from_local.inv().apply(target_vec_world)
        tangential_local = np.array(
            [0.0, target_vec_local[1], target_vec_local[2]], dtype=np.float64
        )
        tangential_distance = float(np.linalg.norm(tangential_local[1:]))
        while tangential_distance <= self.switch_distance_m:
            next_index = self._next_index(self.target_index)
            if next_index == self.target_index:
                self.path_finished = True
                break
            self.target_index = next_index
            self.waypoints_advanced += 1
            switched = True
            if self.closed and self.waypoints_advanced >= len(self.waypoints_world):
                self.completed_laps += 1
                self.path_finished = True
                break
            target = self.current_target()
            target_vec_world = target - current_pos_world
            target_vec_local = rot_world_from_local.inv().apply(target_vec_world)
            tangential_local = np.array(
                [0.0, target_vec_local[1], target_vec_local[2]], dtype=np.float64
            )
            tangential_distance = float(np.linalg.norm(tangential_local[1:]))
            if not self.closed and self.target_index == len(self.waypoints_world) - 1:
                break
        if self.path_finished or tangential_distance <= 1e-12:
            step_local = np.zeros(3, dtype=np.float64)
        else:
            step_local = self.step_size_m / tangential_distance * tangential_local
        return TangentialCommand(
            delta_forward=float(step_local[2]),
            delta_lateral=float(step_local[1]),
            target_index=int(self.target_index),
            target_point_world=np.array(target, dtype=np.float64),
            tangential_distance=tangential_distance,
            switched=switched,
            path_finished=bool(self.path_finished),
            completed_laps=int(self.completed_laps),
        )

    def _next_index(self, idx):
        if self.closed:
            return (int(idx) + 1) % len(self.waypoints_world)
        return min(int(idx) + 1, len(self.waypoints_world) - 1)


def build_horizontal_circle_follower_from_contact(
    contact_pos_world,
    sphere_center_world,
    num_points,
    step_size_m,
    switch_distance_m=None,
    start_angle_offset_rad=0.0,
):
    """Create a flat horizontal circle through the stabilized contact pose."""
    contact_pos_world = np.asarray(contact_pos_world, dtype=np.float64).reshape(3)
    sphere_center_world = np.asarray(sphere_center_world, dtype=np.float64).reshape(3)
    center_xy = sphere_center_world[:2]
    radius_xy = float(np.linalg.norm(contact_pos_world[:2] - center_xy))
    if radius_xy <= 1e-09:
        raise ValueError(
            "contact point is too close to sphere center in xy to define a circle"
        )
    start_angle = float(
        np.arctan2(
            contact_pos_world[1] - center_xy[1], contact_pos_world[0] - center_xy[0]
        )
    )
    waypoints = build_horizontal_circle_waypoints(
        center_xy=center_xy,
        radius=radius_xy,
        z_height=float(contact_pos_world[2]),
        num_points=num_points,
        start_angle_rad=start_angle + float(start_angle_offset_rad),
    )
    follower = ConstantSpeedWaypointFollower(
        waypoints_world=waypoints,
        step_size_m=step_size_m,
        switch_distance_m=switch_distance_m,
        closed=True,
    )
    follower.set_target_to_nearest(contact_pos_world, advance=True)
    return follower
