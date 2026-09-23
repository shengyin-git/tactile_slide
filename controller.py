"""Turn tactile force, contact position, and path heading into a small pose step."""

import numpy as np

TARGET_FORCE = 10.0  # Sum of tactile deformation values, not Newtons.
FORCE_TOLERANCE = 0.25
MAX_NORMAL_STEP = 6e-5  # Metres per control step.
MAX_ROTATION_STEP = 0.06  # Radians per control step.
CONTACT_CENTER = (59.5, 79.5)  # Centre of the 120 x 160 tactile image.


def rotation_step(error, gain, tolerance):
    """Ignore small errors, otherwise turn toward the target with a bounded step."""
    if abs(error) <= tolerance:
        return 0.0
    return float(np.clip(gain * error, -MAX_ROTATION_STEP, MAX_ROTATION_STEP))


class TactileController:
    def __init__(self, dt=0.02):
        self.dt = dt
        self.previous_force_error = None

    def step(self, force, center, lateral=0.0, forward=0.0, heading=0.0):
        """Return [normal, lateral, forward, roll, pitch, yaw] in the sensor frame.

        Roll, pitch, and yaw rotate about the forward, lateral, and normal axes.
        The gains and limits match the original sphere example.
        """
        # Press or retract to maintain tactile contact (proportional + derivative).
        error = TARGET_FORCE - force
        if abs(error) <= FORCE_TOLERANCE:
            normal = 0.0
            self.previous_force_error = None
        else:
            derivative = (
                0.0
                if self.previous_force_error is None
                else (error - self.previous_force_error) / self.dt
            )
            normal = np.clip(
                1e-4 * error + 1e-6 * derivative, -MAX_NORMAL_STEP, MAX_NORMAL_STEP
            )
            self.previous_force_error = error

        # Tilt the sensor to keep the contact patch centred on its tactile image.
        error_u, error_v = (
            (0.0, 0.0)
            if center is None
            else (CONTACT_CENTER[0] - center[0], CONTACT_CENTER[1] - center[1])
        )
        roll = rotation_step(error_u, 2.4e-3, 2.0)
        pitch = -rotation_step(error_v, 2.4e-3, 2.0)
        yaw = -rotation_step(heading, 4.8e-2, np.deg2rad(0.1))
        return np.array([normal, lateral, forward, roll, pitch, yaw], dtype=float)
