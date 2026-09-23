"""DIGIT sliding on a sphere with the original tactile feedback controller."""

import fractions
import math
from pathlib import Path

import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation as R

# Compatibility with urdfpy's NetworkX dependency in actexplore (Python 3.9).
if not hasattr(fractions, "gcd"):
    fractions.gcd = math.gcd

from controller import DeltaPoseController
from path_following import build_horizontal_circle_follower_from_contact
from tacto import Sensor

ASSETS = Path(__file__).resolve().parent / "assets"


class SphereSlideEnv:
    """Kinematic pose updates driven by rendered tactile contact feedback."""

    def __init__(self, gui=True):
        self.gui = bool(gui)
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        if self.cid < 0:
            raise RuntimeError("Could not connect to PyBullet.")
        self.sensor = None
        try:
            self._setup()
        except BaseException:
            self.close()
            raise

    def _setup(self):
        p.setGravity(0, 0, 0, physicsClientId=self.cid)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.cid)
        p.resetDebugVisualizerCamera(
            cameraDistance=0.75,
            cameraYaw=35,
            cameraPitch=-40,
            cameraTargetPosition=[0, 0, 0.2],
            physicsClientId=self.cid,
        )
        plane = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=self.cid)
        p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=plane, physicsClientId=self.cid
        )
        self.sensor = Sensor(
            width=120, height=160, background=ASSETS / "background.png", cid=self.cid
        )
        gel = self.sensor.renderer.conf.sensor.gel
        self.gel_origin_local = np.array(gel.origin, dtype=np.float64)
        self.gel_width, self.gel_height = float(gel.width), float(gel.height)
        self.sphere_center = np.array([0.04, 0.0, 0.0])
        sphere_path = str(ASSETS / "sphere_small.urdf")
        self.sphere_id = p.loadURDF(
            sphere_path,
            basePosition=self.sphere_center,
            useFixedBase=True,
            globalScaling=0.4 / 0.06,
            physicsClientId=self.cid,
        )
        self.sensor.add_object(sphere_path, self.sphere_id, globalScaling=0.4 / 0.06)
        orientation = R.from_matrix([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).as_quat()
        self.sensor_body_id = p.loadURDF(
            str(ASSETS / "digit.urdf"),
            basePosition=[-0.1, 0, 0.41],
            baseOrientation=orientation,
            physicsClientId=self.cid,
        )
        p.changeDynamics(
            self.sensor_body_id, -1, lateralFriction=1.0, physicsClientId=self.cid
        )
        self._previous_origin = p.getBasePositionAndOrientation(
            self.sensor_body_id, physicsClientId=self.cid
        )[0]
        self.sensor.add_camera(self.sensor_body_id, [-1])
        self.controller = DeltaPoseController(
            target_force=10.0,
            kp_force_z=1e-4,
            kd_force_z=1e-6,
            force_deadband=0.25,
            dnormal_max=6e-5,
            target_center=(59.5, 79.5),
            center_deadband_uv_px=[2, 2],
            kp_center_roll=2.4e-3,
            kd_center_roll=0.0,
            droll_max=0.06,
            kp_center_pitch=2.4e-3,
            kd_center_pitch=0.0,
            dpitch_max=0.06,
            kp_center_yaw=4.8e-2,
            kd_center_yaw=0.0,
            dyaw_max=0.06,
            heading_deadband_rad=np.deg2rad(0.1),
            dt=0.02,
        )
        self.controller.reset()
        self.area_distance_samples = []
        self.area_distance_max_samples = 5000
        self.area_distance_bandwidth_px = 384.0
        self.area_distance_min_weight = 1e-6
        self.area_target_filter_alpha = 0.25
        self.area_linear_min_samples = 6
        self.area_projected_target_offset = None

    def observe(self):
        _, depths = self.sensor.render()
        depth = depths[0]
        return {
            "depth": depth,
            "center_px": self._force_center_from_depth(depth),
            "proxy_force": float(np.sum(depth)),
            "pose": p.getBasePositionAndOrientation(
                self.sensor_body_id, physicsClientId=self.cid
            ),
        }

    def apply_delta_pose(self, delta):
        delta = np.asarray(delta, dtype=np.float64).copy()
        delta[:3] = np.clip(delta[:3], -1.0, 1.0)
        delta[3:] = np.clip(delta[3:], -np.deg2rad(4), np.deg2rad(4))
        position, quaternion = p.getBasePositionAndOrientation(
            self.sensor_body_id, physicsClientId=self.cid
        )
        rotation = R.from_quat(quaternion)
        position = np.asarray(position) + rotation.apply(delta[:3])
        quaternion = (rotation * R.from_euler("zyx", delta[3:])).as_quat()
        p.resetBasePositionAndOrientation(
            self.sensor_body_id, position, quaternion, physicsClientId=self.cid
        )
        p.performCollisionDetection(physicsClientId=self.cid)
        obs = self.observe()
        self._draw_origin_path(obs["pose"][0])
        return obs

    def _draw_origin_path(self, position):
        """Trace the actual DIGIT body-frame origin in world coordinates."""
        if not self.gui:
            return
        if np.linalg.norm(np.asarray(position) - self._previous_origin) > 1e-9:
            p.addUserDebugLine(
                self._previous_origin,
                position,
                lineColorRGB=[0.1, 0.8, 1.0],
                lineWidth=2.0,
                lifeTime=0,
                physicsClientId=self.cid,
            )
            self._previous_origin = tuple(position)

    def filter_delta(self, obs, delta, enable=False):
        """Keep the original contact-area calibration and normal-step compensation."""
        delta = np.asarray(delta, dtype=np.float64).copy()
        points, _ = self.extract_contact_patch_points_local(obs["depth"])
        if not points.size:
            return delta
        predicted = R.from_euler("zyx", delta[3:]).inv().apply(points - delta[:3])
        current = points[self.tactile_area_mask_local(points)]
        predicted = predicted[self.predicted_sensor_contact_mask_local(predicted)]
        offset = float(np.mean(current[:, 0])) if current.size else float("nan")
        predicted_offset = (
            float(np.mean(predicted[:, 0])) if predicted.size else float("nan")
        )
        area = int(np.count_nonzero(obs["depth"] > 5e-4))
        force = obs["proxy_force"]
        error = abs(force - self.controller.target_force)
        if error <= self.controller.force_deadband and np.isfinite(offset):
            self.record_area_distance_reference(
                area, offset, np.clip(obs["depth"], 0, None).sum(), error
            )
        projection = self.project_target_offset_from_area(area)
        target = projection["target_offset"]
        correction = predicted_offset - target
        if error > 2 * self.controller.force_deadband:
            if force > self.controller.target_force and correction > 0:
                correction = 0.0
            elif force < self.controller.target_force and correction < 0:
                correction = 0.0
        if (
            enable
            and error <= 2.0
            and projection["used"]
            and np.isfinite(target)
            and np.isfinite(predicted_offset)
        ):
            delta[0] += 0.6 * correction
        delta[0] = np.clip(delta[0], -6e-5, 6e-5)
        return delta

    def press(self, max_steps=600):
        self.controller.reset()
        obs = self.observe()
        for _ in range(max_steps):
            delta = self.controller.compute_delta(
                contact_force=obs["proxy_force"], contact_center_px=obs["center_px"]
            )
            filtered = self.filter_delta(obs, delta, enable=False)
            if np.allclose(delta, 0, atol=1e-6):
                return
            obs = self.apply_delta_pose(filtered)
            yield obs
        if obs["center_px"] is None:
            raise RuntimeError("The sensor did not establish contact with the sphere.")

    def slide(self, max_steps=None):
        self.controller.reset()
        obs = self.observe()
        follower = build_horizontal_circle_follower_from_contact(
            contact_pos_world=obs["pose"][0],
            sphere_center_world=self.sphere_center,
            num_points=30,
            step_size_m=0.008 * 0.02,
            switch_distance_m=8 * 0.008 * 0.02,
            start_angle_offset_rad=np.deg2rad(3),
        )
        for _ in range(6000 if max_steps is None else max_steps):
            position, quaternion = obs["pose"]
            command = follower.compute_command(position, quaternion)
            if command.path_finished:
                return
            self.controller.forward_local = command.delta_forward
            self.controller.lateral_local = command.delta_lateral
            target_local = (
                R.from_quat(quaternion)
                .inv()
                .apply(command.target_point_world - position)
            )
            delta = self.controller.compute_delta(
                contact_force=obs["proxy_force"],
                contact_center_px=obs["center_px"],
                target_heading_error_rad=float(
                    np.arctan2(target_local[1], target_local[2])
                ),
            )
            obs = self.apply_delta_pose(self.filter_delta(obs, delta))
            yield obs
        if max_steps is None:
            raise RuntimeError("The circular path did not finish within 6000 steps.")

    def close(self):
        try:
            if self.sensor is not None:
                self.sensor.renderer.r.delete()
                self.sensor = None
        finally:
            if p.isConnected(self.cid):
                p.disconnect(self.cid)

    def record_area_distance_reference(
        self, area_px, offset, volume_proxy, force_error
    ):
        area = float(area_px)
        offset = float(offset)
        volume_proxy = float(volume_proxy)
        force_error = float(force_error)
        if (
            area <= 1.0
            or not np.isfinite(area)
            or (not np.isfinite(offset))
            or (not np.isfinite(volume_proxy))
            or (not np.isfinite(force_error))
        ):
            return False
        self.area_distance_samples.append(
            {
                "area_px": area,
                "offset": offset,
                "volume_proxy": volume_proxy,
                "force_error": force_error,
            }
        )
        if len(self.area_distance_samples) > int(self.area_distance_max_samples):
            self.area_distance_samples = self.area_distance_samples[
                -int(self.area_distance_max_samples) :
            ]
        return True

    def project_target_offset_from_area(self, area_px):
        if not self.area_distance_samples:
            return {"target_offset": float("nan"), "used": False}
        area = float(area_px)
        if area <= 1.0 or not np.isfinite(area):
            return {"target_offset": float("nan"), "used": False}
        sample_areas = np.array(
            [s["area_px"] for s in self.area_distance_samples], dtype=np.float64
        )
        sample_offsets = np.array(
            [s["offset"] for s in self.area_distance_samples], dtype=np.float64
        )
        sample_force_errors = np.array(
            [s["force_error"] for s in self.area_distance_samples], dtype=np.float64
        )
        bandwidth = float(max(self.area_distance_bandwidth_px, 1.0))
        area_weights = np.exp(-0.5 * ((sample_areas - area) / bandwidth) ** 2)
        force_weights = 1.0 / (1.0 + np.maximum(sample_force_errors, 0.0))
        weights = area_weights * force_weights
        weight_sum = float(np.sum(weights))
        if weight_sum <= float(self.area_distance_min_weight):
            return {"target_offset": float("nan"), "used": False}
        weighted_target = float(np.sum(weights * sample_offsets) / weight_sum)
        linear_target = float("nan")
        enough_samples = len(self.area_distance_samples) >= int(
            self.area_linear_min_samples
        )
        enough_area_variation = (
            np.unique(sample_areas).size >= 2 and float(np.ptp(sample_areas)) > 1.0
        )
        if enough_samples and enough_area_variation:
            try:
                coeffs = np.polyfit(
                    sample_areas, sample_offsets, deg=1, w=np.sqrt(weights)
                )
                linear_target = float(np.polyval(coeffs, area))
                local_mask = weights >= max(1e-06, 0.05 * float(np.max(weights)))
                local_offsets = (
                    sample_offsets[local_mask] if np.any(local_mask) else sample_offsets
                )
                linear_target = float(
                    np.clip(
                        linear_target,
                        float(np.min(local_offsets)),
                        float(np.max(local_offsets)),
                    )
                )
                raw_target = linear_target
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                raw_target = weighted_target
        else:
            raw_target = weighted_target
        if self.area_projected_target_offset is None or not np.isfinite(
            float(self.area_projected_target_offset)
        ):
            target = raw_target
        else:
            alpha = float(np.clip(self.area_target_filter_alpha, 0.0, 1.0))
            target = float(
                (1.0 - alpha) * float(self.area_projected_target_offset)
                + alpha * raw_target
            )
        self.area_projected_target_offset = target
        return {"target_offset": target, "used": True}

    def depth_to_local_surface_point_cloud(self, depth):
        depth = np.asarray(depth, dtype=np.float64)
        (m, n) = depth.shape
        y = np.linspace(
            self.gel_origin_local[1] - self.gel_width / 2.0,
            self.gel_origin_local[1] + self.gel_width / 2.0,
            n,
        )
        z = np.linspace(
            self.gel_origin_local[2] - self.gel_height / 2.0,
            self.gel_origin_local[2] + self.gel_height / 2.0,
            m,
        )
        (yy, zz) = np.meshgrid(y, z)
        xx = self.gel_origin_local[0] - np.clip(depth, 0.0, None)
        return np.stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)], axis=1)

    def extract_contact_patch_points_local(self, depth, eps=5e-05):
        depth = np.asarray(depth, dtype=np.float64)
        point_cloud_local = self.depth_to_local_surface_point_cloud(depth)
        contact_mask = depth.reshape(-1) > float(eps)
        return (point_cloud_local[contact_mask], contact_mask)

    def tactile_area_mask_local(self, points_local):
        points_local = np.asarray(points_local, dtype=np.float64)
        if points_local.size == 0:
            return np.zeros((0,), dtype=bool)
        y_min = float(self.gel_origin_local[1] - self.gel_width / 2.0)
        y_max = float(self.gel_origin_local[1] + self.gel_width / 2.0)
        z_min = float(self.gel_origin_local[2] - self.gel_height / 2.0)
        z_max = float(self.gel_origin_local[2] + self.gel_height / 2.0)
        return (
            (points_local[:, 1] >= y_min)
            & (points_local[:, 1] <= y_max)
            & (points_local[:, 2] >= z_min)
            & (points_local[:, 2] <= z_max)
        )

    def predicted_sensor_contact_mask_local(self, points_local, depth_eps=5e-05):
        points_local = np.asarray(points_local, dtype=np.float64)
        if points_local.size == 0:
            return np.zeros((0,), dtype=bool)
        predicted_depth = float(self.gel_origin_local[0]) - points_local[:, 0]
        return self.tactile_area_mask_local(points_local) & (
            predicted_depth > float(depth_eps)
        )

    def _force_center_from_depth(self, rel_depth, eps=0.0005, gamma=1.2):
        d = np.clip(rel_depth, 0.0, None)
        d[d < eps] = 0.0
        w = d**gamma
        s = np.sum(w)
        if s <= 1e-12:
            return None
        (ys, xs) = np.indices(w.shape)
        return (float(np.sum(xs * w) / s), float(np.sum(ys * w) / s))
