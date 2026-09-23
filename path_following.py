"""Follow one horizontal circle using tangential steps in the sensor frame."""

import numpy as np
from scipy.spatial.transform import Rotation


class CirclePath:
    def __init__(self, start, sphere_center, step_size):
        offset = np.asarray(start)[:2] - np.asarray(sphere_center)[:2]
        radius = np.linalg.norm(offset)
        if radius <= 1e-9:
            raise ValueError("The sensor must start away from the sphere's pole.")
        # Match the original example: 30 waypoints, starting 3 degrees ahead.
        angle = np.arctan2(offset[1], offset[0]) + np.deg2rad(3)
        angles = angle + np.linspace(0, 2 * np.pi, 30, endpoint=False)
        self.points = np.column_stack(
            (
                sphere_center[0] + radius * np.cos(angles),
                sphere_center[1] + radius * np.sin(angles),
                np.full(30, start[2]),
            )
        )
        self.step_size = step_size
        nearest = np.argmin(np.linalg.norm(self.points - start, axis=1))
        self.target = (int(nearest) + 1) % len(self.points)
        self.visited = 0

    def step(self, position, quaternion):
        """Return (lateral step, forward step, heading error), or None after a lap."""
        world_to_sensor = Rotation.from_quat(quaternion).inv()
        while self.visited < len(self.points):
            target = world_to_sensor.apply(self.points[self.target] - position)
            distance = np.linalg.norm(target[1:])
            if distance > 8 * self.step_size:
                lateral, forward = self.step_size * target[1:] / distance
                return lateral, forward, float(np.arctan2(target[1], target[2]))
            self.target = (self.target + 1) % len(self.points)
            self.visited += 1
        return None
