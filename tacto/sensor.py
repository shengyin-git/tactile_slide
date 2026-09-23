# Copyright (c) Facebook, Inc. and its affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import collections
import os
from dataclasses import dataclass
import cv2
import numpy as np
import pybullet as p
import trimesh
from urdfpy import URDF
from .renderer import Renderer


def _get_default_config(filename):
    return os.path.join(os.path.dirname(os.path.realpath(__file__)), filename)


def get_digit_config_path():
    return _get_default_config("config_digit.yml")


@dataclass
class Link:
    obj_id: int
    link_id: int
    cid: int

    def get_pose(self):
        if self.link_id < 0:
            (position, orientation) = p.getBasePositionAndOrientation(
                self.obj_id, physicsClientId=self.cid
            )
        else:
            (position, orientation) = p.getLinkState(
                self.obj_id, self.link_id, physicsClientId=self.cid
            )[:2]
        orientation = p.getEulerFromQuaternion(orientation, physicsClientId=self.cid)
        return (position, orientation)


class Sensor:
    def __init__(self, width=120, height=160, background=None, config_path=None, cid=0):
        self.cid = cid
        background = cv2.imread(str(background)) if background is not None else None
        self.renderer = Renderer(
            width, height, background, config_path or get_digit_config_path()
        )
        self.rel_depth_threshold = 5e-05
        self.cameras = {}
        self.nb_cam = 0
        self.objects = {}
        self.object_poses = {}
        self.normal_forces = {}
        self._static = None

    @property
    def height(self):
        return self.renderer.height

    @property
    def width(self):
        return self.renderer.width

    @property
    def background(self):
        return self.renderer.background

    def add_camera(self, obj_id, link_ids):
        """
        Add camera into tacto

        self.cameras format: {
            "cam0": Link,
            "cam1": Link,
            ...
        }
        """
        if not isinstance(link_ids, collections.abc.Sequence):
            link_ids = [link_ids]
        for link_id in link_ids:
            cam_name = "cam" + str(self.nb_cam)
            self.cameras[cam_name] = Link(obj_id, link_id, self.cid)
            self.nb_cam += 1

    def add_object(self, urdf_fn, obj_id, globalScaling=1.0):
        robot = URDF.load(urdf_fn)
        for link_id, link in enumerate(robot.links):
            if len(link.visuals) == 0:
                continue
            link_id = link_id - 1
            visual = link.visuals[0]
            obj_trimesh = visual.geometry.meshes[0]
            obj_trimesh.visual = trimesh.visual.ColorVisuals()
            pose = visual.origin
            mesh = visual.geometry.mesh
            if mesh is not None and mesh.scale is not None:
                S = np.eye(4, dtype=np.float64)
                S[:3, :3] = np.diag(mesh.scale)
                pose = pose.dot(S)
            inertial = link.inertial
            if inertial is not None and inertial.origin is not None:
                pose = np.linalg.inv(inertial.origin).dot(pose)
            pose = np.diag([globalScaling] * 3 + [1]).dot(pose)
            obj_trimesh = obj_trimesh.apply_transform(pose)
            obj_name = "{}_{}".format(obj_id, link_id)
            self.objects[obj_name] = Link(obj_id, link_id, self.cid)
            (position, orientation) = self.objects[obj_name].get_pose()
            self.renderer.add_object(
                obj_trimesh, obj_name, position=position, orientation=orientation
            )

    def _update_object_poses(self):
        """
        Update the pose of each objects registered in tacto simulator
        """
        for obj_name in self.objects.keys():
            self.object_poses[obj_name] = self.objects[obj_name].get_pose()

    def get_force(self, cam_name):
        obj_id = self.cameras[cam_name].obj_id
        link_id = self.cameras[cam_name].link_id
        pts = p.getContactPoints(
            bodyA=obj_id, linkIndexA=link_id, physicsClientId=self.cid
        )
        self.normal_forces[cam_name] = collections.defaultdict(float)
        for pt in pts:
            body_id_b = pt[2]
            link_id_b = pt[4]
            obj_name = "{}_{}".format(body_id_b, link_id_b)
            if obj_name not in self.objects:
                continue
            self.normal_forces[cam_name][obj_name] += pt[9]
        return self.normal_forces[cam_name]

    @property
    def static(self):
        if self._static is None:
            (colors, _) = self.renderer.render(noise=False)
            depths = [np.zeros_like(d0) for d0 in self.renderer.depth0]
            self._static = (colors, depths)
        return self._static

    def _render_static(self):
        (colors, depths) = self.static
        colors = [self.renderer._add_noise(color) for color in colors]
        return (colors, depths)

    def render(self):
        """
        Render tacto images from each camera's view.
        """
        self._update_object_poses()
        colors = []
        rel_depths = []
        for i in range(self.nb_cam):
            cam_name = "cam" + str(i)
            normal_forces = self.get_force(cam_name)
            if normal_forces:
                (position, orientation) = self.cameras[cam_name].get_pose()
                self.renderer.update_camera_pose(position, orientation)
                (color, abs_depth) = self.renderer.render(
                    self.object_poses, normal_forces
                )
                rel_depth_list = abs_depth.copy()
                for j in range(len(rel_depth_list)):
                    rel_depth_list[j] = self.renderer.depth0[j] - abs_depth[j]
                rel_depth_list[0][rel_depth_list[0] <= self.rel_depth_threshold] = 0
                rel_depth = rel_depth_list[0]
                abs_depth[0][rel_depth == 0] = 0
            else:
                (color, rel_depth) = self._render_static()
                rel_depth = rel_depth[0]
            colors += color
            rel_depths.append(rel_depth)
        return (colors, rel_depths)
