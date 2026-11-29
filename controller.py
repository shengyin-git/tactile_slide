"""Turn tactile force, contact position, and path heading into a small pose step."""

import numpy as np

TARGET_FORCE = 10.0  # Newtons of simulated normal contact force.
FORCE_TOLERANCE = 0.25  # Newtons.
NORMAL_FORCE_RATE_GAIN = 0.002  # Metres per newton per second.
MAX_NORMAL_STEP = 1.8e-4  # Metres per control step.
MAX_ROTATION_STEP = 0.06  # Radians per control step.
CONTACT_CENTER = (59.5, 79.5)  # Centre of the 120 x 160 tactile image.


def rotation_step(error, gain, tolerance):
    """Ignore small errors, otherwise turn toward the target with a bounded step."""
    if abs(error) <= tolerance:
        return 0.0
    return float(np.clip(gain * error, -MAX_ROTATION_STEP, MAX_ROTATION_STEP))


class TactileController:
    def __init__(self, dt=0.02):
        self.normal_force_gain = NORMAL_FORCE_RATE_GAIN * dt

    def step(self, force, center, lateral=0.0, forward=0.0, heading=0.0):
        """Return [normal, lateral, forward, roll, pitch, yaw] in the sensor frame.

        Roll, pitch, and yaw rotate about the forward, lateral, and normal axes.
        """
        # Press or retract based on the solver's normal contact force.
        error = TARGET_FORCE - force
        normal = (
            0.0
            if abs(error) <= FORCE_TOLERANCE
            else float(np.clip(self.normal_force_gain * error, -MAX_NORMAL_STEP, MAX_NORMAL_STEP))
        )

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
