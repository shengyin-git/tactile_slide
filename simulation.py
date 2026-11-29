"""Scene setup, tactile observations, and the press-then-slide sequence."""

import fractions
import math
import time
from pathlib import Path

import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation as R

# Compatibility with urdfpy's NetworkX dependency in actexplore (Python 3.9).
if not hasattr(fractions, "gcd"):
    fractions.gcd = math.gcd

from controller import FORCE_TOLERANCE, TARGET_FORCE, TactileController
from path_following import CirclePath
from tacto import Sensor

ASSETS = Path(__file__).resolve().parent / "assets"
MAX_NORMAL_FORCE = 20.0  # Newtons.


class SphereSlideEnv:
    """Move the DIGIT sensor using tactile feedback and show its origin trace."""

    def __init__(self, gui=True, dt=0.02):
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("The control timestep must be positive and finite.")
        self.gui = gui
        self.dt = dt
        self.physics_substeps = math.ceil(dt / 0.001)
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
        p.setTimeStep(self.dt / self.physics_substeps, physicsClientId=self.cid)
        p.setPhysicsEngineParameter(numSolverIterations=100, physicsClientId=self.cid)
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
        self.sphere_center = np.array([0.04, 0.0, 0.0])
        sphere_path = str(ASSETS / "sphere_small.urdf")
        # Enlarge the bundled 6 cm sphere mesh to a 40 cm radius.
        self.sphere_id = p.loadURDF(
            sphere_path,
            basePosition=self.sphere_center,
            useFixedBase=True,
            globalScaling=0.4 / 0.06,
            physicsClientId=self.cid,
        )
        self.sensor.add_object(sphere_path, self.sphere_id, globalScaling=0.4 / 0.06)
        # Align the gel with the sphere before loading it. A tilted flat
        # collider can otherwise bear load on an edge outside the tactile patch.
        self._target_position = np.array([-0.1, 0.0, 0.41])
        gel_center = self._target_position + [gel.origin[2], gel.origin[1], -gel.origin[0]]
        inward = self.sphere_center - gel_center
        inward /= np.linalg.norm(inward)
        lateral = np.cross([1.0, 0.0, 0.0], inward)
        lateral /= np.linalg.norm(lateral)
        forward = np.cross(inward, lateral)
        orientation = R.from_matrix(np.column_stack((inward, lateral, forward))).as_quat()
        self.sensor_body_id = p.loadURDF(
            str(ASSETS / "digit.urdf"),
            basePosition=self._target_position,
            baseOrientation=orientation,
            physicsClientId=self.cid,
        )
        p.changeDynamics(
            self.sensor_body_id, -1,
            lateralFriction=1.0, contactStiffness=2500.0, contactDamping=15.0,
            physicsClientId=self.cid,
        )
        self.pose_constraint = p.createConstraint(
            self.sensor_body_id, -1, -1, -1, p.JOINT_FIXED,
            [0, 0, 0], [0, 0, 0], self._target_position,
            childFrameOrientation=orientation, physicsClientId=self.cid,
        )
        self._previous_origin = tuple(self._target_position)
        self.sensor.add_camera(self.sensor_body_id, [-1])
        self.controller = TactileController(self.dt)

    def observe(self):
        _, depths = self.sensor.render()
        depth = depths[0]
        return {
            "depth": depth,
            "center_px": self._contact_center_from_depth(depth),
            "normal_force": float(sum(self.sensor.get_force("cam0").values())),
            "pose": p.getBasePositionAndOrientation(
                self.sensor_body_id, physicsClientId=self.cid
            ),
        }

    def move(self, delta):
        started = time.monotonic()
        delta = np.asarray(delta, dtype=np.float64).copy()
        delta[:3] = np.clip(delta[:3], -1.0, 1.0)
        delta[3:] = np.clip(delta[3:], -np.deg2rad(4), np.deg2rad(4))
        _, quaternion = p.getBasePositionAndOrientation(
            self.sensor_body_id, physicsClientId=self.cid
        )
        rotation = R.from_quat(quaternion)
        # Accumulate the pose target so a zero normal step maintains preload.
        self._target_position += rotation.apply(delta[:3])
        quaternion = (rotation * R.from_euler("zyx", delta[3:])).as_quat()
        p.changeConstraint(
            self.pose_constraint, self._target_position,
            jointChildFrameOrientation=quaternion, maxForce=30.0,
            physicsClientId=self.cid,
        )
        for _ in range(self.physics_substeps):
            p.stepSimulation(physicsClientId=self.cid)
        obs = self.observe()
        force = obs["normal_force"]
        if force > MAX_NORMAL_FORCE:
            raise RuntimeError(f"TACTO normal force exceeded {MAX_NORMAL_FORCE:g} N ({force:.2f} N).")
        self._draw_origin_path(obs["pose"][0])
        if self.gui:
            time.sleep(max(0.0, self.dt - (time.monotonic() - started)))
        return obs

    def _draw_origin_path(self, position):
        """Trace the actual DIGIT body-frame origin in world coordinates."""
        if not self.gui:
            return
        if np.linalg.norm(np.asarray(position) - self._previous_origin) > 1e-09:
            p.addUserDebugLine(
                self._previous_origin,
                position,
                lineColorRGB=[0.1, 0.8, 1.0],
                lineWidth=2.0,
                lifeTime=0,
                physicsClientId=self.cid,
            )
            self._previous_origin = tuple(position)

    def press(self):
        """Press down until force and contact-centering errors are small."""
        if not p.isConnected(self.cid):
            return
        observation = self.observe()
        stable_steps = 0
        for _ in range(600):
            if not p.isConnected(self.cid):
                return
            force, center = observation["normal_force"], observation["center_px"]
            delta = self.controller.step(force, center)
            settled = (
                abs(force - TARGET_FORCE) <= FORCE_TOLERANCE
                and center is not None
                and np.allclose(delta[3:], 0.0, atol=1e-6)
            )
            stable_steps = stable_steps + 1 if settled else 0
            if stable_steps == 3:
                return
            observation = self.move(delta)
        raise RuntimeError(
            f"The sensor did not stabilize at {TARGET_FORCE:g} N "
            f"(last force {observation['normal_force']:.2f} N)."
        )

    def slide(self, speed=0.008, max_steps=None):
        """Follow one circular lap, maintaining tactile contact at each step."""
        if not p.isConnected(self.cid):
            return
        observation = self.observe()
        path = CirclePath(observation["pose"][0], self.sphere_center, speed * self.dt)
        for _ in range(6000 if max_steps is None else max_steps):
            if not p.isConnected(self.cid):
                return
            command = path.step(*observation["pose"])
            if command is None:
                return
            lateral, forward, heading = command
            delta = self.controller.step(
                observation["normal_force"],
                observation["center_px"],
                lateral=lateral,
                forward=forward,
                heading=heading,
            )
            observation = self.move(delta)
        if max_steps is None:
            raise RuntimeError("The circular path did not finish within 6000 steps.")

    def wait_until_closed(self):
        while p.isConnected(self.cid):
            time.sleep(0.05)

    def close(self):
        try:
            if self.sensor is not None:
                self.sensor.renderer.r.delete()
                self.sensor = None
        finally:
            if p.isConnected(self.cid):
                p.disconnect(self.cid)

    def _contact_center_from_depth(self, rel_depth, eps=0.0005, gamma=1.2):
        d = np.clip(rel_depth, 0.0, None)
        d[d < eps] = 0.0
        w = d**gamma
        s = np.sum(w)
        if s <= 1e-12:
            return None
        ys, xs = np.indices(w.shape)
        return (float(np.sum(xs * w) / s), float(np.sum(ys * w) / s))
