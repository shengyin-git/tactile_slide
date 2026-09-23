"""Tactile force, contact-centering, and heading feedback from the sphere demo."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PID1D:
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    i_limit: float = 1000000.0
    dt: float = 0.02
    out_limit: Optional[float] = None

    def __post_init__(self):
        self.i_term = 0.0
        self.prev_err = 0.0
        self.has_prev = False

    def reset(self):
        self.i_term = 0.0
        self.prev_err = 0.0
        self.has_prev = False

    def step(self, err):
        self.i_term = float(
            np.clip(self.i_term + err * self.dt, -self.i_limit, self.i_limit)
        )
        d_err = 0.0 if not self.has_prev else (err - self.prev_err) / self.dt
        self.prev_err = float(err)
        self.has_prev = True
        out = self.kp * err + self.ki * self.i_term + self.kd * d_err
        if self.out_limit is not None:
            out = float(np.clip(out, -self.out_limit, self.out_limit))
        return float(out)


class DeltaPoseController:
    """Convert tactile contact and heading errors to a body-local pose step.

    Translation axes are normal, lateral, forward. Rotation axes are forward,
    lateral, normal (the original demo's roll, pitch, yaw convention).
    """

    def __init__(
        self,
        target_force=10,
        kp_force_z=0.0002,
        ki_force_z=0.0,
        kd_force_z=8e-05,
        force_deadband=0.5,
        dnormal_max=6e-05,
        target_center=[80, 70],
        center_deadband_uv_px=[2, 2],
        kp_center_roll=0.0007,
        ki_center_roll=0.0,
        kd_center_roll=0.0002,
        droll_max=np.deg2rad(0.15),
        kp_center_pitch=0.0007,
        ki_center_pitch=0.0,
        kd_center_pitch=0.0002,
        dpitch_max=np.deg2rad(0.15),
        kp_center_yaw=None,
        ki_center_yaw=0.0,
        kd_center_yaw=None,
        dyaw_max=None,
        roll_from_u_sign=1.0,
        pitch_from_v_sign=-1.0,
        yaw_from_heading_sign=-1.0,
        heading_deadband_rad=np.deg2rad(2.0),
        dt=0.02,
    ):
        self.target_force = target_force
        self.force_deadband = force_deadband
        self.pid_force_normal = PID1D(
            kp_force_z, ki_force_z, kd_force_z, out_limit=dnormal_max, dt=dt
        )
        self.desired_center_px = target_center
        self.center_deadband_px = center_deadband_uv_px
        self.pid_roll = PID1D(
            kp_center_roll, ki_center_roll, kd_center_roll, out_limit=droll_max, dt=dt
        )
        self.pid_pitch = PID1D(
            kp_center_pitch,
            ki_center_pitch,
            kd_center_pitch,
            out_limit=dpitch_max,
            dt=dt,
        )
        self.pid_yaw = PID1D(
            kp_center_roll if kp_center_yaw is None else kp_center_yaw,
            ki_center_yaw,
            kd_center_roll if kd_center_yaw is None else kd_center_yaw,
            out_limit=droll_max if dyaw_max is None else dyaw_max,
            dt=dt,
        )
        self.roll_from_u_sign = float(roll_from_u_sign)
        self.pitch_from_v_sign = float(pitch_from_v_sign)
        self.yaw_from_heading_sign = float(yaw_from_heading_sign)
        self.heading_deadband_rad = float(max(0.0, heading_deadband_rad))
        self.ev_filt = 0.0
        self.ef_filt = 0.0
        self.dt = float(dt)

    def reset(self, delta_forward=0.0, delta_lateral=0.0):
        self.forward_local = delta_forward
        self.lateral_local = delta_lateral
        self.ev_filt = 0.0
        self.eu_filt = 0.0
        self.ef_filt = 0.0

    def compute_delta(
        self, contact_center_px=None, contact_force=None, target_heading_error_rad=None
    ):
        d_forward = self.forward_local
        d_lateral = self.lateral_local
        ef = float(self.target_force - contact_force)
        af = 1.0
        self.ef_filt = float((1.0 - af) * self.ef_filt + af * ef)
        ef_ctrl = float(self.ef_filt)
        if abs(ef_ctrl) <= float(self.force_deadband):
            d_normal = 0.0
            self.pid_force_normal.reset()
        else:
            d_normal = self.pid_force_normal.step(ef_ctrl)
        if contact_center_px is not None:
            eu = float(self.desired_center_px[0] - contact_center_px[0])
            ev = float(self.desired_center_px[1] - contact_center_px[1])
        else:
            (eu, ev) = (0.0, 0.0)
        (dead_u, dead_v) = (self.center_deadband_px[0], self.center_deadband_px[1])
        if abs(eu) <= dead_u:
            droll = 0.0
            self.pid_roll.reset()
        else:
            droll_cmd = self.pid_roll.step(eu)
            droll = self.roll_from_u_sign * droll_cmd
        a = 1.0
        self.ev_filt = float((1.0 - a) * self.ev_filt + a * ev)
        ev_ctrl = float(self.ev_filt)
        if abs(ev_ctrl) <= dead_v:
            dpitch = 0.0
            self.pid_pitch.reset()
        else:
            dpitch_cmd = self.pid_pitch.step(ev_ctrl)
            dpitch = self.pitch_from_v_sign * dpitch_cmd
        if target_heading_error_rad is None:
            dyaw = 0.0
            heading_err = 0.0
            self.pid_yaw.reset()
        else:
            heading_err = float(target_heading_error_rad)
            if abs(heading_err) <= self.heading_deadband_rad:
                dyaw = 0.0
                self.pid_yaw.reset()
            else:
                dyaw_cmd = self.pid_yaw.step(heading_err)
                dyaw = self.yaw_from_heading_sign * dyaw_cmd
        dpose = np.array(
            [d_normal, d_lateral, d_forward, droll, dpitch, dyaw], dtype=np.float64
        )
        return dpose
