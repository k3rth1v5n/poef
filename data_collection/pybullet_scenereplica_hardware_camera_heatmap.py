import os
import sys
import time
import numpy as np
import pybullet as p
# import open3d as o3d
# import trimesh
import argparse
import scipy
import matplotlib.pyplot as plt
from pybullet_api import Fetch, Panda
from transforms3d.quaternions import mat2quat
from utils import *


class SceneReplicaEnv():

    def __init__(self, urdf_filename, data_dir, robot_name='fetch', scene_type='tabletop', mobile=False, gui=True, seed=42):

        self.data_dir = data_dir
        self.model_dir = os.path.join(data_dir, "objects")
        self.scenes_path = os.path.join(data_dir, "final_scenes", "scene_data")
        self.scene_type = scene_type
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._renders = True
        self._egl_render = False
        self.connected = False

        self._window_width = 640
        self._window_height = 480
        self.object_uids = []
        self.hz = 240
        self._timeStep = 1. / float(self.hz)
        self.root_dir = os.path.dirname(os.path.abspath(__file__))
        self.gui = gui
        self.connect()
        if 'fetch' in robot_name:
            base_position = np.array([0.0, 0.0, 0.0])
            arm_height = 1.1
        elif robot_name == 'panda':
            base_position = np.array([0.05, 0, 0.7])
            arm_height = 0
        else:
            # print(f'robot {robot_name} not supported')
            sys.exit(1)
        if mobile:
            base_position[0] = base_position[0] - 2.0
        self.base_position = base_position
        self.arm_height = arm_height
        self.recorded_gripper_position = None

        self.ycb_object_names = (
            "003_cracker_box",
            "004_sugar_box",
            "008_pudding_box",
            "005_tomato_soup_can",
            "007_tuna_fish_can",
            "006_mustard_bottle",
            "021_bleach_cleanser",
            "011_banana",
            "040_large_marker",
        )

        self.reset(urdf_filename, robot_name, base_position, mobile)

    def connect(self):
        """
        Connect pybullet.
        """
        if self.gui:
            self.cid = p.connect(p.GUI)
        else:
            self.cid = p.connect(p.DIRECT)

    def start(self):
        p.setRealTimeSimulation(1)

    def stop(self):
        p.setRealTimeSimulation(0)

    def reset(self, urdf_filename, robot_name, base_position, mobile):

        p.resetSimulation()
        p.setTimeStep(self._timeStep)
        p.setPhysicsEngineParameter(
            enableConeFriction=1,
        )
        p.setGravity(0, 0, -9.81)
        p.stepSimulation()

        # set camera for recording propurse
        # Set the camera settings.
        if self.scene_type == 'tabletop':
            self.look = [0.8, 0, 0.8]
            if mobile:
                self.distance = 4.0
            else:
                self.distance = 1.8
            self.pitch = -41.0
            self.yaw = 15
        else:
            self.look = [0.45, 0, 1.0]
            if mobile:
                self.distance = 4.5
            else:
                self.distance = 1.6
            self.pitch = -25.0
            self.yaw = -45.0
        self.roll = 0
        self.fov = 60.0
        self._view_matrix = p.computeViewMatrixFromYawPitchRoll(
            self.look, self.distance, self.yaw, self.pitch, self.roll, 2
        )
        aspect = float(self._window_width) / self._window_height
        self.near = 0.1
        self.far = 10
        self._proj_matrix = p.computeProjectionMatrixFOV(
            self.fov, aspect, self.near, self.far
        )

        # Set plane
        plane_file = os.path.join(
            self.root_dir, '../data/objects/floor/model_normalized.urdf')  # _white
        self.plane_id = p.loadURDF(plane_file, [0, 0, 0])
        self.light_position = np.array([-1.0, 0, 2.5])

        # set robot
        if 'fetch' in robot_name:
            self.robot = Fetch(urdf_filename, base_position,
                               self.scene_type, fix_base=not mobile)
        elif robot_name == 'panda':
            self.robot = Panda(urdf_filename, base_position,
                               self.scene_type, fix_base=not mobile)
        self.robot.retract()

        # Set table
        if self.scene_type == 'tabletop':
            table_file = os.path.join(
                self.root_dir, '../data/objects/cafe_table/cafe_table.urdf')
            texture_file = os.path.join(
                self.root_dir, '../data/objects/cafe_table/materials/textures/Maple.jpg')
            texture_id = p.loadTexture(texture_file)
            self.obj_path = [plane_file, table_file]
            # z_offset = -0.03  # difference between Real World and table CAD model
            z_offset = 0
            self.table_or_shelf_pos = np.array([0.8, 0, z_offset])
            self.table_id = p.loadURDF(table_file, self.table_or_shelf_pos)
            p.changeVisualShape(self.table_id, -1, textureUniqueId=texture_id)
            self.table_height = 0.75
            p.changeDynamics(
                self.table_id,
                -1,
                restitution=0.1,
                spinningFriction=1.0,
                rollingFriction=1.0,
                lateralFriction=1.0,
            )
        elif self.scene_type == 'shelf':
            shelf_file = os.path.join(
                self.root_dir, '../data/objects/shelf/shelf.urdf')
            self.obj_path = [plane_file, shelf_file]
            # z_offset = -0.03  # difference between Real World and table CAD model
            z_offset = 0.7 + 0.25
            self.table_or_shelf_pos = np.array([0.9, 0, z_offset])
            self.shelf_orn = [0, 0, 1, 0]
            self.shelf_id = p.loadURDF(
                shelf_file, self.table_or_shelf_pos, self.shelf_orn)
            self.shelf_height = 0.8
            self.shelf_interval = 0.2
            p.changeDynamics(
                self.shelf_id,
                -1,
                restitution=0.1,
                spinningFriction=1.0,
                rollingFriction=1.0,
                lateralFriction=1.0,
            )

        # cache objects
        self.object_uids = []
        self.object_names = []
        self.cache_object_poses = []
        self.cache_objects()

    def update_view_matrix(self):
        self._view_matrix = p.computeViewMatrixFromYawPitchRoll(
            self.look, self.distance, self.yaw, self.pitch, self.roll, 2
        )

    def cache_objects(self):
        """
        Load all YCB objects and set up (only work for single apperance)
        """
        num = len(self.ycb_object_names)
        pose = np.zeros([num, 3])
        pose[:, 0] = -2.0 - np.linspace(0, 4, num)  # place in the back
        pose[:, 1] = 2
        for i, name in enumerate(self.ycb_object_names):
            # print(f'loading {name}')
            trans = pose[i]
            orn = [0, 0, 0, 1]
            self.cache_object_poses.append(
                (trans.copy(), np.array(orn).copy()))
            uid = self._add_mesh(
                os.path.join(self.model_dir, name,
                             "model_normalized.urdf"), trans, orn
            )  # xyzw
            self.object_uids.append(uid)
            self.object_names.append(name+f"{i}")
            p.changeDynamics(
                uid, -1,
                # Weigh your actual object. YCB objects are documented.
                mass=0.150,
                # Rubber fingertip on ABS: ~0.6–0.8 (not 1.2+)
                lateralFriction=0.7,
                spinningFriction=0.005,      # Keep low — high values are unphysical
                rollingFriction=0.005,       # Same — only meaningful for spheres/cylinders
                restitution=0.01,            # Near-zero for rigid non-bouncy objects
                linearDamping=0.04,          # PyBullet default — fine to leave
                angularDamping=0.04,
                frictionAnchor=True,
                contactStiffness=30000,      # Tune to match sim-to-real contact depth
                contactDamping=1000,
            )

    def setup_scene_at(self, obj, x, y, yaw=None):
        """
        Spawn `obj` at a fixed (x, y) position in world frame.

        Parameters
        ----------
        obj  : str   — YCB object folder name, e.g. "025_mug"
        x, y : float — world-frame position (robot base is at self.base_position)
        yaw  : float — rotation around Z in radians; random if None

        Returns
        -------
        meta : dict  — same schema as setup_scene()
        """
        for uid in getattr(self, "object_uids", []):
            try:
                p.removeBody(uid)
            except Exception:
                pass

        self.object_uids = []
        self.object_names = []
        self.cache_object_poses = []

        if yaw is None:
            yaw = self.rng.uniform(0, 2 * np.pi)

        urdf_file = os.path.join(
            self.model_dir, obj, "model_normalized.urdf")

        # measure height from AABB so the object sits on the table
        tmp_uid = self._add_mesh(urdf_file, [0, 0, 0], [0, 0, 0, 1])
        aabb_min, aabb_max = p.getAABB(tmp_uid)
        half_height = (aabb_max[2] - aabb_min[2]) / 2.0
        p.removeBody(tmp_uid)

        position = np.array([
            x,
            y,
            self.table_or_shelf_pos[2] + half_height + 0.80,
        ])
        quat = np.array([0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)])

        uid = self._add_mesh(urdf_file, position.tolist(), quat.tolist())
        self.object_uids.append(uid)
        self.object_names.append("object0")
        self.cache_object_poses.append((position.copy(), quat.copy()))

        poses = np.zeros((1, 7))
        poses[0, :3] = position
        poses[0, 3:] = quat

        meta = {
            "object_names": ["object0"],
            "model_name":   obj,
            "poses":        poses,
            "yaw":          float(yaw),
            "spawn_x":      float(x),
            "spawn_y":      float(y),
        }

        self.set_object_pose("object0", position, quat.tolist())
        self.set_robot_pose(self.base_position, orn=[0, 0, 1, 0])
        self.start()
        for _ in range(50):
            p.stepSimulation()

        self.meta_poses = {"object0": [position, quat]}
        return meta
    # def setup_scene(
    #     self,
    #     scene_id,
    #     object_list=(
    #         "003_cracker_box",
    #         "004_sugar_box",
    #         "005_tomato_soup_can",
    #         "006_mustard_bottle",
    #         "008_pudding_box",
    #         "011_banana",
    #         "021_bleach_cleanser",
    #         "040_large_marker",
    #     ),
    #     fwd_range=(0.40, 0.60),
    #     lat_range=(-0.20, 0.20),
    #     fwd_steps=3,
    #     lat_steps=3,
    #     yaw_steps=8,
    #     grasp_steps=5,      # ← NEW: grasps per (object, pos, yaw) cell
    # ):
    #     """
    #     scene_id decodes as (fastest → slowest):
    #         grasp_idx : 0 .. grasp_steps-1
    #         yaw_idx   : 0 .. yaw_steps-1
    #         lat_idx   : 0 .. lat_steps-1
    #         fwd_idx   : 0 .. fwd_steps-1
    #         obj_idx   : 0 .. N_obj-1

    #     Total = 8 × 3 × 3 × 8 × 5 = 2880 scene_ids
    #     """
    #     assert len(object_list) > 0

    #     N_obj = len(object_list)
    #     total = N_obj * fwd_steps * lat_steps * yaw_steps * grasp_steps

    #     sid = scene_id % total
    #     grasp_idx = sid % grasp_steps
    #     yaw_idx = (sid // grasp_steps) % yaw_steps
    #     lat_idx = (sid // (grasp_steps * yaw_steps)) % lat_steps
    #     fwd_idx = (sid // (grasp_steps * yaw_steps * lat_steps)) % fwd_steps
    #     obj_idx = (sid // (grasp_steps * yaw_steps *
    #                lat_steps * fwd_steps)) % N_obj

    #     model_name = object_list[obj_idx]
    #     dist_fwd = np.linspace(fwd_range[0], fwd_range[1], fwd_steps)[fwd_idx]
    #     dist_lat = np.linspace(lat_range[0], lat_range[1], lat_steps)[lat_idx]
    #     yaw = yaw_idx * (2 * np.pi / yaw_steps)

    #     # ---- Clear -------------------------------------------------------
    #     for uid in getattr(self, "object_uids", []):
    #         try:
    #             p.removeBody(uid)
    #         except Exception:
    #             pass
    #     self.object_uids = []
    #     self.object_names = []
    #     self.cache_object_poses = []

    #     # ---- Height ------------------------------------------------------
    #     urdf_file = os.path.join(
    #         self.model_dir, model_name, "model_normalized.urdf")
    #     tmp_uid = self._add_mesh(urdf_file, [0, 0, 0], [0, 0, 0, 1])
    #     aabb_min, aabb_max = p.getAABB(tmp_uid)
    #     obj_height = aabb_max[2] - aabb_min[2]
    #     p.removeBody(tmp_uid)

    #     # ---- Pose --------------------------------------------------------
    #     position = np.array([
    #         self.base_position[0] + dist_fwd,
    #         self.base_position[1] + dist_lat,
    #         self.table_or_shelf_pos[2] + obj_height / 2 + 0.80,
    #     ])
    #     quat = np.array([0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)])

    #     # ---- Spawn -------------------------------------------------------
    #     uid = self._add_mesh(urdf_file, position.tolist(), quat.tolist())
    #     self.object_uids.append(uid)
    #     self.object_names.append("object0")
    #     self.cache_object_poses.append((position.copy(), quat.copy()))

    #     self.set_object_pose("object0", position, quat.tolist())
    #     self.set_robot_pose(self.base_position, orn=[0, 0, 1, 0])
    #     self.start()
    #     time.sleep(0.5)
    #     self.meta_poses = {"object0": [position, quat]}

    #     # ---- Meta --------------------------------------------------------
    #     poses_arr = np.zeros((1, 7))
    #     poses_arr[0, :3] = position
    #     poses_arr[0, 3:] = quat

    #     meta = {
    #         "object_names": ["object0"],
    #         "model_name":   model_name,
    #         "poses":        poses_arr,
    #         "yaw":          float(yaw),
    #         "grasp_idx":    grasp_idx,      # ← which grasp attempt this is
    #     }

    #     filename_meta = os.path.join(
    #         self.data_dir, "final_scenes", "metadata", f"meta-{scene_id:06d}.mat"
    #     )
    #     os.makedirs(os.path.dirname(filename_meta), exist_ok=True)
    #     # scipy.io.savemat(filename_meta, meta)

    #     return meta
    def setup_scene(
        self, obj,
        object_list=(
            # "003_cracker_box",
            # "004_sugar_box",
            # "008_pudding_box",
            # "005_tomato_soup_can",
            # "007_tuna_fish_can",
            "006_mustard_bottle",
            # "021_bleach_cleanser",
            # "011_banana",
            # "040_large_marker",
        ),
    ):
        # Clear existing objects
        ood = False
        if ood:
            object_list = [
                # "009_gelatin_box",
                # "010_potted_meat_can",
                # "024_bowl",
                # "025_mug",
                # "035_power_drill",
                # "037_scissors",
                # "052_extra_large_clamp",
            ]
        for uid in getattr(self, "object_uids", []):
            try:
                p.removeBody(uid)
            except Exception:
                pass

        self.object_uids = []
        self.object_names = []
        self.cache_object_poses = []

        # Seeded RNG for reproducibility
        rng = self.rng
        object_list = [obj]
        # Pick a random object and random pose
        model_name = rng.choice(object_list)
        dist_fwd = rng.uniform(0.40, 0.60)
        dist_lat = rng.uniform(-0.20, 0.20)
        yaw = rng.uniform(0, 2 * np.pi)

        # Measure height
        urdf_file = os.path.join(
            self.model_dir, model_name, "model_normalized.urdf")
        tmp_uid = self._add_mesh(urdf_file, [0, 0, 0], [0, 0, 0, 1])
        aabb_min, aabb_max = p.getAABB(tmp_uid)
        l = aabb_max[2] - aabb_min[2]
        p.removeBody(tmp_uid)

        # Final pose
        position = np.array([
            self.base_position[0] + dist_fwd,
            self.base_position[1] + dist_lat,
            self.table_or_shelf_pos[2] + l / 2 + 0.80,
        ])

        quat = np.array([0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)])

        # Spawn
        uid = self._add_mesh(urdf_file, position.tolist(), quat.tolist())
        self.object_uids.append(uid)
        self.object_names.append("object0")
        self.cache_object_poses.append((position.copy(), quat.copy()))

        # Save metadata
        poses = np.zeros((1, 7))
        poses[0, :3] = position
        poses[0, 3:] = quat

        meta = {
            "object_names": ["object0"],
            "model_name":   model_name,
            "poses":        poses,
            "yaw":          float(yaw),
        }

        # filename_meta = os.path.join(self.data_dir, "final_scenes", "metadata", f"meta-{scene_id:06d}.mat")
        # os.makedirs(os.path.dirname(filename_meta), exist_ok=True)
        # scipy.io.savemat(filename_meta, meta)

        self.set_object_pose("object0", position, quat.tolist())
        self.set_robot_pose(self.base_position, orn=[0, 0, 1, 0])
        self.start()
        # time.sleep(2.0)
        for _ in range(50):
            p.stepSimulation()

        self.meta_poses = {"object0": [position, quat]}

        return meta

    def reset_scene(self, set_objects):
        # reset scene
        for obj in set_objects:
            pos, orn = self.meta_poses[obj]
            self.set_object_pose(obj, pos, orn)
        for _ in range(100):
            p.stepSimulation()

    def _add_mesh(self, obj_file, trans, quat, scale=1):
        """
        Add a mesh with URDF file.
        """
        bid = p.loadURDF(obj_file, trans, quat, globalScaling=scale,
                         flags=p.URDF_ENABLE_CACHED_GRAPHICS_SHAPES)
        return bid

    def reset_objects(self, object_name):
        idx = self.object_uids[self.object_names.index(object_name)]
        p.resetBasePositionAndOrientation(
            idx,
            [0, 1, 0.1],
            [0, 0, 0, 1],
        )

    def get_object_pose(self, name):
        index = self.object_names.index(name)
        return p.getBasePositionAndOrientation(self.object_uids[index])

    def set_object_pose(self, name, pos, orn):
        idx = self.object_uids[self.object_names.index(name)]
        p.resetBasePositionAndOrientation(idx, pos, orn)

    def get_robot_pose(self):
        return p.getBasePositionAndOrientation(self.robot._id)

    def set_robot_pose(self, pos, orn):
        p.resetBasePositionAndOrientation(self.robot._id, pos, orn)

    def pybullet_show_frame(self, T, axis_len=0.2, line_width=3):
        """
        Visualize a coordinate frame in PyBullet

        T: 4x4 transform (world/base → frame)
        """

        origin = T[:3, 3]

        x_axis = origin + axis_len * T[:3, 0]
        y_axis = origin + axis_len * T[:3, 1]
        z_axis = origin + axis_len * T[:3, 2]

        # X → red
        p.addUserDebugLine(origin, x_axis, [1, 0, 0], line_width)

        # Y → green
        p.addUserDebugLine(origin, y_axis, [0, 1, 0], line_width)

        # Z → blue
        p.addUserDebugLine(origin, z_axis, [0, 0, 1], line_width)

    # def get_camera_view(self):
    #     """
    #     Get camera view from the robot
    #     """
    #     cam_view_matrix, cam_pose = self.robot.get_camera_pose_hardware()
    #     self.pybullet_show_frame(cam_pose)
    #     base_pos, base_orn = p.getBasePositionAndOrientation(self.robot._id)
    #     base_T = np.eye(4)
    #     base_T[:3, 3] = base_pos

    #     # quaternion (xyzw) → rotation matrix
    #     rot = np.array(p.getMatrixFromQuaternion(base_orn)).reshape(3, 3)
    #     base_T[:3, :3] = rot

    #     self.pybullet_show_frame(base_T)
    #     fov = 45
    #     aspect = float(self._window_width) / (self._window_height)
    #     z_near = 0.1
    #     z_far = 10
    #     proj_matrix = p.computeProjectionMatrixFOV(
    #         fov, aspect, z_near, z_far
    #     )

    #     lightDistance = 2.0
    #     light_position = np.array([-1.0, 0, 2.5])
    #     lightDirection = self.table_or_shelf_pos - light_position
    #     lightColor = np.array([1.0, 1.0, 1.0])
    #     return (
    #         cam_view_matrix,
    #         proj_matrix,
    #         lightDistance,
    #         lightColor,
    #         lightDirection,
    #         z_near,
    #         z_far,
    #         cam_pose,
    #     )
    # def get_camera_view(self):
    #     """
    #     Get camera view from the robot
    #     """
    #     cam_view_matrix, cam_pose = self.robot.get_camera_pose_hardware()
    #     self.pybullet_show_frame(cam_pose)
    #     base_pos, base_orn = p.getBasePositionAndOrientation(self.robot._id)
    #     base_T = np.eye(4)
    #     base_T[:3, 3] = base_pos

    #     # quaternion (xyzw) → rotation matrix
    #     rot = np.array(p.getMatrixFromQuaternion(base_orn)).reshape(3, 3)
    #     base_T[:3, :3] = rot

    #     self.pybullet_show_frame(base_T)

    #     # ── D455 camera specs ─────────────────────────────────────────────────────
    #     fov = 57.0  # D455 vertical FOV in degrees
    #     aspect = float(self._window_width) / self._window_height  # 640/480
    #     z_near = 0.6   # D455 min operating range
    #     z_far = 6.0   # D455 max operating range

    #     proj_matrix = p.computeProjectionMatrixFOV(
    #         fov, aspect, z_near, z_far
    #     )

    #     lightDistance = 2.0
    #     light_position = np.array([-1.0, 0, 2.5])
    #     lightDirection = self.table_or_shelf_pos - light_position
    #     lightColor = np.array([1.0, 1.0, 1.0])

    #     return (
    #         cam_view_matrix,
    #         proj_matrix,
    #         lightDistance,
    #         lightColor,
    #         lightDirection,
    #         z_near,
    #         z_far,
    #         cam_pose,
    #     )
    def get_camera_view(self):
        """
        Get camera view from the robot
        """
        cam_view_matrix, cam_pose = self.robot.get_camera_pose_hardware()
        self.pybullet_show_frame(cam_pose)
        base_pos, base_orn = p.getBasePositionAndOrientation(self.robot._id)
        base_T = np.eye(4)
        base_T[:3, 3] = base_pos

        # quaternion (xyzw) → rotation matrix
        rot = np.array(p.getMatrixFromQuaternion(base_orn)).reshape(3, 3)
        base_T[:3, :3] = rot

        self.pybullet_show_frame(base_T)
        w = self._window_width
        h = self._window_height

        # camera intrinsics (use this everywhere)
        fx = 381.36
        fy = 381.36
        cx = w / 2.0
        cy = h / 2.0

        z_near = 0.4
        z_far = 6.0   # IMPORTANT: not 10

        # correct OpenGL projection matrix (WITH principal point)
        proj = np.array([
            [2*fx/w,        0,   (w - 2*cx)/w,                        0],
            [0,        2*fy/h,  -(h - 2*cy)/h,                        0],
            [0,             0,  -(z_far+z_near)/(z_far -
                                                 z_near),  -2*z_far*z_near/(z_far-z_near)],
            [0,             0,               -1,                        0],
        ], dtype=np.float64)

        proj_matrix = proj.T.flatten().tolist()
        lightDistance = 2.0
        light_position = np.array([-1.0, 0, 2.5])
        lightDirection = self.table_or_shelf_pos - light_position
        lightColor = np.array([1.0, 1.0, 1.0])

        return (
            cam_view_matrix,
            proj_matrix,
            lightDistance,
            lightColor,
            lightDirection,
            z_near,
            z_far,
            cam_pose,
        )

    def get_observation(self):
        """
        Get observation and visualize
        """

        (
            cam_view_matrix,
            proj_matrix,
            lightDistance,
            lightColor,
            lightDirection,
            near,
            far,
            cam_pose,
        ) = self.get_camera_view()

        _, _, rgba, depth, mask = p.getCameraImage(width=self._window_width,
                                                   height=self._window_height,
                                                   viewMatrix=cam_view_matrix,
                                                   projectionMatrix=proj_matrix,
                                                   lightDirection=lightDirection,
                                                   lightColor=lightColor,
                                                   lightDistance=lightDistance,
                                                   physicsClientId=self.cid,
                                                   renderer=p.ER_BULLET_HARDWARE_OPENGL)

        # transform depth from NDC to actual depth
        depth = far * near / (far - (far - near) * depth)
        depth = depth.astype(np.float32)
        valid = (depth > near) & (depth < far)

        # 1. Depth-dependent Gaussian noise
        sigma = 0.0005 + 0.002 * depth**2
        depth[valid] += np.random.normal(0, sigma[valid])
        depth = np.clip(depth, 0.0, far)  # ← add this one line
        w = self._window_width
        h = self._window_height

        intrinsic_matrix = np.array([
            [381.36, 0, w / 2.0],
            [0, 381.36, h / 2.0],
            [0, 0, 1]
        ])
        # self.visualize_data(rgba, depth, mask, depth_pc)
        return rgba, depth, mask, cam_pose, intrinsic_matrix

    def build_projection_matrix_from_K(K, w, h, near, far):
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        proj = np.array([
            [2*fx/w,        0,   (w - 2*cx)/w,                        0],
            [0,        2*fy/h,  -(h - 2*cy)/h,                        0],
            [0,             0,  -(far+near)/(far-near),  -
             2*far*near/(far-near)],
            [0,             0,               -1,                        0],
        ], dtype=np.float64)

        return proj.T.flatten().tolist()

    def visualize_data(self, rgba, depth, mask, depth_pc):
        # visualization
        fig = plt.figure()
        # print(self.object_names)
        # print(self.object_uids)

        # show RGB image
        ax = fig.add_subplot(2, 2, 1)
        plt.imshow(rgba[:, :, :3])
        ax.set_title('RGB image')

        # show depth image
        ax = fig.add_subplot(2, 2, 2)
        plt.imshow(depth)
        ax.set_title('depth image')

        # show segmentation mask
        ax = fig.add_subplot(2, 2, 3)
        plt.imshow(mask)
        ax.set_title('segmentation mask')

        ax = fig.add_subplot(2, 2, 4, projection='3d')
        pc_base = depth_pc.points
        ax.scatter(pc_base[:, 0], pc_base[:, 1],
                   pc_base[:, 2], marker='.', color='r')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('3D ploud cloud in robot base')
        set_axes_equal(ax)
        plt.show()

    def step(self, action):
        self.robot.cmd(action)
        for _ in range(400):
            p.stepSimulation()

    def write_video_frame(self, video_writer):
        _, _, rgba, depth, mask = p.getCameraImage(
            width=self._window_width,
            height=self._window_height,
            viewMatrix=self._view_matrix,
            projectionMatrix=self._proj_matrix,
            physicsClientId=self.cid,
        )
        video_writer.write(rgba[:, :, [2, 1, 0]].astype(np.uint8))

    def execute_plan(self, plan, video_writer=None):
        '''
        @ param plan: shape (ndof, T)
        '''
        for t in range(plan.shape[1]):
            self.robot.cmd(plan[:, t])
            if t >= plan.shape[1] - 5:
                num = 500
            else:
                num = 200
            for _ in range(num):
                p.stepSimulation()

            if video_writer is not None:
                _, _, rgba, depth, mask = p.getCameraImage(
                    width=self._window_width,
                    height=self._window_height,
                    viewMatrix=self._view_matrix,
                    projectionMatrix=self._proj_matrix,
                    physicsClientId=self.cid,
                )
                video_writer.write(rgba[:, :, [2, 1, 0]].astype(np.uint8))
                # fig = plt.figure()
                # plt.imshow(rgba[:, :, :3])
                # plt.show()

    def compute_reward(self, object_name):
        """Calculates the reward for the episode.

        The reward is 1 if one of the objects is above height
        """
        reward = 0
        pos_prev, _ = self.meta_poses[object_name]
        pos_gripper_prev = self.recorded_gripper_position
        dis_prev = np.linalg.norm(
            np.array(pos_prev) - np.array(pos_gripper_prev))

        pos, _ = self.get_object_pose(object_name)
        pos_gripper, _ = p.getLinkState(
            self.robot._id, self.robot.ee_index)[:2]
        dis = np.linalg.norm(np.array(pos) - np.array(pos_gripper))
        if np.absolute(dis_prev - dis) < 0.1:
            reward = 1
        return reward

    def record_gripper_position(self):
        pos, orn = p.getLinkState(self.robot._id, self.robot.ee_index)[:2]
        self.recorded_gripper_position = pos

    def retract(self, retract_distance=0.3, video_writer=None):
        """Retract step."""
        qc = self.robot.q()
        # keep gripper closed
        for idx in self.robot.finger_index:
            qc[idx] = 0

        self.step(qc)  # grasp
        pos, orn = p.getLinkState(self.robot._id, self.robot.ee_index)[:2]
        num = 10
        offset = retract_distance / num
        for i in range(10):
            pos = (pos[0], pos[1], pos[2] + offset)
            jointPoses = np.array(p.calculateInverseKinematics(
                self.robot._id, self.robot.ee_index, pos))
            for idx in self.robot.finger_index:
                jointPoses[idx] = 0.0
            self.step(jointPoses.tolist())

            if video_writer is not None:
                _, _, rgba, depth, mask = p.getCameraImage(
                    width=self._window_width,
                    height=self._window_height,
                    viewMatrix=self._view_matrix,
                    projectionMatrix=self._proj_matrix,
                    physicsClientId=self.cid,
                )
                video_writer.write(rgba[:, :, [2, 1, 0]].astype(np.uint8))


def make_args():
    parser = argparse.ArgumentParser(
        description="Generate grid and spawn objects", add_help=True
    )
    parser.add_argument(
        "-r",
        "--robot",
        type=str,
        default="panda",
        help="Robot name",
    )
    parser.add_argument(
        "-d",
        "--data_dir",
        type=str,
        default="/home/keerthi/GraspTrajOpt/scenereplica_data/",
        help="SceneReplica data directory",
    )
    parser.add_argument(
        "-t",
        "--scene_type",
        type=str,
        default="tabletop",
        help="tabletop or shelf",
    )
    parser.add_argument(
        "-s",
        "--scene_id",
        type=int,
        default=10,
        help="SceneReplica scene id",
    )
    args = parser.parse_args()
    return args


# main function
if __name__ == '__main__':
    args = make_args()
    robot_name = args.robot
    data_dir = args.data_dir
    scene_id = args.scene_id
    scene_type = args.scene_type
    urdf_filename = '/home/keerthi/GraspTrajOpt/data/robots/panda/panda.urdf'

    # create the table environment
    env = SceneReplicaEnv(urdf_filename, data_dir,
                          robot_name, scene_type)
    for scene_id in [36, 84, 68, 10, 77, 148, 48, 25, 104, 38, 27, 122, 141, 65, 39, 83, 130, 161, 33, 56]:
        env.start()
        # env.robot.move_to_xy(x_delta=2.0, y_delta=0.0)
        env.setup_scene("003_cracker_box")
        rgba, depth, mask, cam_pose, intrinsic_matrix = env.get_observation()
        input('next scene?')
