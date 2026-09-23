"""Optional contact-area calibration and compensation for the next normal step."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from controller import FORCE_TOLERANCE, MAX_NORMAL_STEP, TARGET_FORCE


class DepthCompensation:
    def __init__(self, gel):
        self.origin = np.asarray(gel.origin, dtype=float)
        half_size = np.array([gel.width, gel.height]) / 2
        self.lower = self.origin[1:] - half_size
        self.upper = self.origin[1:] + half_size
        self.samples = deque(maxlen=5000)
        self.target = None

    def _inside_gel(self, points):
        return np.all(
            (points[:, 1:] >= self.lower) & (points[:, 1:] <= self.upper), axis=1
        )

    def _contact_points(self, depth):
        depth = np.asarray(depth, dtype=float)
        height, width = depth.shape
        y, z = np.meshgrid(
            np.linspace(self.lower[0], self.upper[0], width),
            np.linspace(self.lower[1], self.upper[1], height),
        )
        x = self.origin[0] - np.clip(depth, 0, None)
        points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        return points[depth.ravel() > 5e-5]

    def _target_offset(self, area):
        """Estimate the normal offset associated with stable contact at this area."""
        if not self.samples or area <= 1:
            return None
        areas, offsets, errors = np.asarray(self.samples).T
        weights = np.exp(-0.5 * ((areas - area) / 384.0) ** 2) / (
            1 + np.maximum(errors, 0)
        )
        if weights.sum() <= 1e-6:
            return None
        target = float(np.sum(weights * offsets) / weights.sum())
        if len(self.samples) >= 6 and np.ptp(areas) > 1:
            try:
                line = np.polyfit(areas, offsets, deg=1, w=np.sqrt(weights))
                local = offsets[weights >= max(1e-6, 0.05 * weights.max())]
                target = float(
                    np.clip(np.polyval(line, area), local.min(), local.max())
                )
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                pass
        self.target = (
            target if self.target is None else 0.75 * self.target + 0.25 * target
        )
        return self.target

    def apply(self, observation, delta, enable=True):
        """Learn during pressing; optionally adjust the normal step during sliding."""
        delta = np.asarray(delta, dtype=float).copy()
        depth = observation["depth"]
        points = self._contact_points(depth)
        if not points.size:
            return delta
        current = points[self._inside_gel(points)]
        predicted = (
            Rotation.from_euler("zyx", delta[3:]).inv().apply(points - delta[:3])
        )
        predicted = predicted[
            self._inside_gel(predicted) & (self.origin[0] - predicted[:, 0] > 5e-5)
        ]
        offset = float(np.mean(current[:, 0])) if current.size else float("nan")
        next_offset = (
            float(np.mean(predicted[:, 0])) if predicted.size else float("nan")
        )
        force = observation["proxy_force"]
        error = abs(force - TARGET_FORCE)
        area = int(np.count_nonzero(depth > 5e-4))
        if error <= FORCE_TOLERANCE and area > 1 and np.isfinite(offset):
            self.samples.append((area, offset, error))
        target = self._target_offset(area)
        if enable and error <= 2 and target is not None and np.isfinite(next_offset):
            correction = next_offset - target
            if error > 2 * FORCE_TOLERANCE:
                if (force > TARGET_FORCE and correction > 0) or (
                    force < TARGET_FORCE and correction < 0
                ):
                    correction = 0.0
            delta[0] += 0.6 * correction
        delta[0] = np.clip(delta[0], -MAX_NORMAL_STEP, MAX_NORMAL_STEP)
        return delta
