# Copyright (c) Facebook, Inc. and its affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Set backend platform for OpenGL render (pyrender.OffscreenRenderer)
- Pyglet, the same engine that runs the pyrender viewer. This requires an active
  display manager, so you can’t run it on a headless server. This is the default option.
- OSMesa, a software renderer. require extra install OSMesa.
  (https://pyrender.readthedocs.io/en/latest/install/index.html#installing-osmesa)
- EGL, which allows for GPU-accelerated rendering without a display manager.
  Requires NVIDIA’s drivers.

The handle for EGL is egl (preferred, require NVIDIA driver),
The handle for OSMesa is osmesa.
Default is pyglet, which requires active window
"""

import os

if not os.environ.get("PYOPENGL_PLATFORM") and (not os.environ.get("DISPLAY")):
    os.environ["PYOPENGL_PLATFORM"] = "egl"
import cv2
import numpy as np
import pyrender
import trimesh
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R


def euler2matrix(angles=[0, 0, 0], translation=[0, 0, 0], xyz="xyz", degrees=False):
    r = R.from_euler(xyz, angles, degrees=degrees)
    pose = np.eye(4)
    pose[:3, 3] = translation
    pose[:3, :3] = r.as_matrix()
    return pose


class Renderer:
    def __init__(self, width, height, background, config_path):
        """

        :param width: scalar
        :param height: scalar
        :param background: image
        :param config_path:
        """
        self._width = width
        self._height = height
        if background is not None:
            self.set_background(background)
        else:
            self._background_real = None
        self.conf = OmegaConf.load(config_path)
        self.force_enabled = (
            self.conf.sensor.force is not None and self.conf.sensor.force.enable
        )
        if self.force_enabled:
            self.min_force = self.conf.sensor.force.range_force[0]
            self.max_force = self.conf.sensor.force.range_force[1]
            self.max_deformation = self.conf.sensor.force.max_deformation
        self.shadow_enabled = (
            "shadow" in self.conf.sensor.lights and self.conf.sensor.lights.shadow
        )
        self.spot_light_enabled = (
            "spot" in self.conf.sensor.lights and self.conf.sensor.lights.spot
        )
        self.flags_render = 0
        if self.shadow_enabled:
            assert self.spot_light_enabled == True
            self.flags_render |= (
                pyrender.constants.RenderFlags.RGBA
                | pyrender.constants.RenderFlags.SHADOWS_SPOT
            )
        self._init_pyrender()

    @property
    def height(self):
        return self._height

    @property
    def width(self):
        return self._width

    @property
    def background(self):
        return self._background_real

    def _init_pyrender(self):
        """
        Initialize pyrender
        """
        self.scene = pyrender.Scene()
        "\n        objects format:\n            {obj_name: pyrender node}\n        "
        self.object_nodes = {}
        self.current_object_nodes = {}
        self.current_light_nodes = []
        self.cam_light_ids = []
        self._init_gel()
        self._init_camera()
        self._init_light()
        self.r = pyrender.OffscreenRenderer(self.width, self.height)
        (colors, depths) = self.render(
            object_poses=None, noise=False, calibration=False
        )
        self.depth0 = depths
        self._background_sim = colors

    def _init_gel(self):
        """
        Add gel surface in the scene
        """
        gel_trimesh = self._generate_gel_trimesh()
        mesh_gel = pyrender.Mesh.from_trimesh(gel_trimesh, smooth=False)
        self.gel_pose0 = np.eye(4)
        self.gel_node = pyrender.Node(mesh=mesh_gel, matrix=self.gel_pose0)
        self.scene.add_node(self.gel_node)

    def _generate_gel_trimesh(self):
        g = self.conf.sensor.gel
        origin = g.origin
        (X0, Y0, Z0) = (origin[0], origin[1], origin[2])
        (W, H) = (g.width, g.height)
        if hasattr(g, "mesh") and g.mesh is not None:
            gel_trimesh = trimesh.load(g.mesh)
            matrix = np.eye(4)
            matrix[[0, 1, 2], [0, 1, 2]] = 1.02
            gel_trimesh = gel_trimesh.apply_transform(matrix)
        elif not g.curvature:
            gel_trimesh = trimesh.Trimesh(
                vertices=[
                    [X0, Y0 + W / 2, Z0 + H / 2],
                    [X0, Y0 + W / 2, Z0 - H / 2],
                    [X0, Y0 - W / 2, Z0 - H / 2],
                    [X0, Y0 - W / 2, Z0 + H / 2],
                ],
                faces=[[0, 1, 2], [2, 3, 0]],
            )
        else:
            N = g.countW
            M = int(N * H / W)
            R = g.R
            zrange = g.curvatureMax
            y = np.linspace(Y0 - W / 2, Y0 + W / 2, N)
            z = np.linspace(Z0 - H / 2, Z0 + H / 2, M)
            (yy, zz) = np.meshgrid(y, z)
            h = R - np.maximum(0, R**2 - (yy - Y0) ** 2 - (zz - Z0) ** 2) ** 0.5
            xx = X0 - zrange * h / h.max()
            gel_trimesh = self._generate_trimesh_from_depth(xx)
        return gel_trimesh

    def _init_camera(self):
        """
        Set up camera
        """
        self.camera_nodes = []
        self.camera_zero_poses = []
        conf_cam = self.conf.sensor.camera
        self.nb_cam = len(conf_cam)
        for i in range(self.nb_cam):
            cami = conf_cam[i]
            camera = pyrender.PerspectiveCamera(
                yfov=np.deg2rad(cami.yfov),
                znear=cami.znear,
                aspectRatio=cami.width / cami.height,
            )
            camera_zero_pose = euler2matrix(
                angles=np.deg2rad(cami.orientation), translation=cami.position
            )
            self.camera_zero_poses.append(camera_zero_pose)
            camera_node = pyrender.Node(camera=camera, matrix=camera_zero_pose)
            self.scene.add_node(camera_node)
            self.camera_nodes.append(camera_node)
            self.cam_light_ids.append(list(cami.lightIDList))

    def _init_light(self):
        """
        Set up light
        """
        light = self.conf.sensor.lights
        origin = np.array(light.origin)
        xyz = []
        if light.polar:
            thetas = light.xrtheta.thetas
            rs = light.xrtheta.rs
            xs = light.xrtheta.xs
            for i in range(len(thetas)):
                theta = np.pi / 180 * thetas[i]
                xyz.append([xs[i], rs[i] * np.cos(theta), rs[i] * np.sin(theta)])
        else:
            xyz = np.array(light.xyz.coords)
        colors = np.array(light.colors)
        intensities = light.intensities
        self.light_nodes = []
        self.light_poses0 = []
        for i in range(len(colors)):
            if not self.spot_light_enabled:
                color = colors[i]
                light_pose_0 = euler2matrix(
                    angles=[0, 0, 0], translation=xyz[i] + origin
                )
                light = pyrender.PointLight(color=color, intensity=intensities[i])
            elif self.spot_light_enabled:
                color = colors[i]
                theta = np.pi / 180 * (thetas[i] - 90)
                tuning_angle = -np.pi / 16
                light_pose_0 = euler2matrix(
                    xyz="yzx",
                    angles=[0, tuning_angle, theta],
                    translation=xyz[i] + origin,
                )
                light = pyrender.SpotLight(
                    color=color,
                    intensity=intensities[i],
                    innerConeAngle=0,
                    outerConeAngle=np.pi / 3,
                )
            light_node = pyrender.Node(light=light, matrix=light_pose_0)
            self.scene.add_node(light_node)
            self.light_nodes.append(light_node)
            self.light_poses0.append(light_pose_0)
            self.current_light_nodes.append(light_node)

    def add_object(
        self, objTrimesh, obj_name, position=[0, 0, 0], orientation=[0, 0, 0]
    ):
        """
        Add object into the scene
        """
        mesh = pyrender.Mesh.from_trimesh(objTrimesh)
        pose = euler2matrix(angles=orientation, translation=position)
        obj_node = pyrender.Node(mesh=mesh, matrix=pose)
        self.scene.add_node(obj_node)
        self.object_nodes[obj_name] = obj_node
        self.current_object_nodes[obj_name] = obj_node

    def update_camera_pose(self, position, orientation):
        """
        Update sensor pose (including camera, lighting, and gel surface)
        """
        pose = euler2matrix(angles=orientation, translation=position)
        for i in range(self.nb_cam):
            camera_pose = pose.dot(self.camera_zero_poses[i])
            self.camera_nodes[i].matrix = camera_pose
        gel_pose = pose.dot(self.gel_pose0)
        self.gel_node.matrix = gel_pose
        for i in range(len(self.light_nodes)):
            light_pose = pose.dot(self.light_poses0[i])
            light_node = self.light_nodes[i]
            light_node.matrix = light_pose

    def update_object_pose(self, obj_name, position, orientation):
        """
        orientation: euler angles
        """
        node = self.object_nodes[obj_name]
        pose = euler2matrix(angles=orientation, translation=position)
        self.scene.set_pose(node, pose=pose)

    def update_light(self, lightIDList):
        """
        Update the light node based on lightIDList, remove the previous light
        """
        for node in self.current_light_nodes:
            self.scene.remove_node(node)
        self.current_light_nodes = []
        for i in lightIDList:
            light_node = self.light_nodes[i]
            self.scene.add_node(light_node)
            self.current_light_nodes.append(light_node)

    def _add_noise(self, color):
        """
        Add Gaussian noise to the RGB image
        :param color:
        :return:
        """
        mean = self.conf.sensor.noise.color.mean
        std = self.conf.sensor.noise.color.std
        if mean != 0 or std != 0:
            noise = np.random.normal(mean, std, color.shape)
            color = np.clip(color + noise, 0, 255).astype(np.uint8)
        return color

    def _calibrate(self, color, camera_index):
        """
        Calibrate simulation wrt real sensor by adding background
        :param color:
        :return:
        """
        if self._background_real is not None:
            diff = (color.astype(np.float) - self._background_sim[camera_index]) * 0.5
            diff = cv2.GaussianBlur(diff, (7, 7), 0)
            color = np.clip(diff[:, :, :3] + self._background_real, 0, 255).astype(
                np.uint8
            )
        return color

    def set_background(self, background):
        self._background_real = cv2.resize(background, (self._width, self._height))
        self._background_real = self._background_real[:, :, ::-1]
        return 0

    def adjust_with_force(self, camera_pos, camera_ori, normal_forces, object_poses):
        """
        Adjust object pose with normal force feedback
        The larger the normal force, the larger indentation
        Currently linear adjustment from force to shift distance
        It can be replaced by non-linear adjustment with calibration from real sensor
        """
        existing_obj_names = list(self.current_object_nodes.keys())
        for obj_name in existing_obj_names:
            if obj_name not in normal_forces:
                self.scene.remove_node(self.current_object_nodes[obj_name])
                self.current_object_nodes.pop(obj_name)
        for obj_name in normal_forces:
            if obj_name not in object_poses:
                continue
            (obj_pos, objOri) = object_poses[obj_name]
            if obj_name not in self.current_object_nodes:
                node = self.object_nodes[obj_name]
                self.scene.add_node(node)
                self.current_object_nodes[obj_name] = node
            if self.force_enabled:
                offset = -1.0
                if obj_name in normal_forces:
                    offset = (
                        min(self.max_force, normal_forces[obj_name]) / self.max_force
                    )
                camera_pos = np.array(camera_pos)
                obj_pos = np.array(obj_pos)
                direction = camera_pos - obj_pos
                direction = direction / (np.sum(direction**2) ** 0.5 + 1e-06)
                obj_pos = obj_pos + offset * self.max_deformation * direction
            self.update_object_pose(obj_name, obj_pos, objOri)

    def _post_process(self, color, depth, camera_index, noise=True, calibration=True):
        if calibration:
            color = self._calibrate(color, camera_index)
        if noise:
            color = self._add_noise(color)
        return (color, depth)

    def render(
        self, object_poses=None, normal_forces=None, noise=True, calibration=True
    ):
        """

        :param object_poses:
        :param normal_forces:
        :param noise:
        :return:
        """
        (colors, depths) = ([], [])
        for i in range(self.nb_cam):
            self.scene.main_camera_node = self.camera_nodes[i]
            self.update_light(self.cam_light_ids[i])
            if object_poses is not None and normal_forces is not None:
                camera_pose = self.camera_nodes[i].matrix
                camera_pos = camera_pose[:3, 3].T
                camera_ori = R.from_matrix(camera_pose[:3, :3]).as_quat()
                self.adjust_with_force(
                    camera_pos, camera_ori, normal_forces, object_poses
                )
            (color, depth) = self.r.render(self.scene, flags=self.flags_render)
            (color, depth) = self._post_process(color, depth, i, noise, calibration)
            colors.append(color)
            depths.append(depth)
        return (colors, depths)

    def _generate_trimesh_from_depth(self, depth):
        g = self.conf.sensor.gel
        origin = g.origin
        (_, Y0, Z0) = (origin[0], origin[1], origin[2])
        (W, H) = (g.width, g.height)
        N = depth.shape[1]
        M = depth.shape[0]
        vertices = []
        faces = []
        y = np.linspace(Y0 - W / 2, Y0 + W / 2, N)
        z = np.linspace(Z0 - H / 2, Z0 + H / 2, M)
        (yy, zz) = np.meshgrid(y, z)
        vertices = np.zeros([N * M, 3])
        vertices[:, 0] = depth.reshape([-1])
        vertices[:, 1] = yy.reshape([-1])
        vertices[:, 2] = zz.reshape([-1])
        faces = np.zeros([(N - 1) * (M - 1) * 6], dtype=np.uint)
        xid = np.arange(N)
        yid = np.arange(M)
        (yyid, xxid) = np.meshgrid(xid, yid)
        ids = yyid[:-1, :-1].reshape([-1]) + xxid[:-1, :-1].reshape([-1]) * N
        faces[::6] = ids
        faces[1::6] = ids + N
        faces[2::6] = ids + 1
        faces[3::6] = ids + 1
        faces[4::6] = ids + N
        faces[5::6] = ids + N + 1
        faces = faces.reshape([-1, 3])
        gel_trimesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        return gel_trimesh
