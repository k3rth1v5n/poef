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


# def load_grasps(data_dir, robot_name, model,  object_list=(
#     "003_cracker_box",
#     "004_sugar_box",
#     "008_pudding_box",
#     "005_tomato_soup_can",
#     "007_tuna_fish_can",
#     "006_mustard_bottle",
#     "021_bleach_cleanser",
#     "011_banana",
#     "040_large_marker",
# )):
#     """
#     Load grasps for objects defined in object_list.

#     Args:
#         data_dir (str): dataset root
#         robot_name (str): 'fetch' or 'panda'
#         model (str): object name (e.g. '005_tomato_soup_can')
#         object_list (list[str]): allowed object names
#     """

#     # --------------------------------------------------
#     # Dataset object gating
#     # --------------------------------------------------
#     if model not in object_list:
#         raise ValueError(
#             f"Object '{model}' not part of dataset. "
#             f"Allowed objects: {object_list}"
#         )

#     # --------------------------------------------------
#     # Load grasps
#     # --------------------------------------------------
#     if 'fetch' in robot_name:
#         grasp_dir = os.path.join(data_dir, "grasp_data", "refined_grasps")
#         grasp_file = os.path.join(
#             grasp_dir, f"fetch_gripper-{model}.json"
#         )

#         if not os.path.exists(grasp_file):
#             raise FileNotFoundError(grasp_file)

#         RT_grasps = parse_grasps(grasp_file)

#     elif robot_name == 'panda':
#         grasp_dir = os.path.join(data_dir, "grasp_data", "panda_simulated")
#         grasp_file = os.path.join(grasp_dir, f"{model}.npy")

#         if not os.path.exists(grasp_file):
#             raise FileNotFoundError(grasp_file)

#         try:
#             simulator_grasp = np.load(grasp_file, allow_pickle=True)
#             RT_grasps = simulator_grasp.item()["transforms"]
#         except Exception:
#             simulator_grasp = np.load(
#                 grasp_file,
#                 allow_pickle=True,
#                 fix_imports=True,
#                 encoding="bytes",
#             )
#             RT_grasps = simulator_grasp.item()[b"transforms"]

#         # Frame correction
#         RT_grasps = RT_grasps @ np.array(rotZ(np.pi / 2))

#     else:
#         raise ValueError(f"Unsupported robot: {robot_name}")

#     return RT_grasps


class SceneReplicaEnv():

    def __init__(self, urdf_filename, data_dir, robot_name='fetch', scene_type='tabletop', mobile=False, gui=True):

        self.data_dir = data_dir
        self.model_dir = os.path.join(data_dir, "objects")
        self.scenes_path = os.path.join(data_dir, "final_scenes", "scene_data")
        self.scene_type = scene_type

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

        # load scene ids
        # filename = os.path.join(data_dir, 'final_scenes', 'scene_ids.txt')
        # self.all_scene_ids = sorted(np.loadtxt(filename).astype(int))
        filename = os.path.join(data_dir, 'final_scenes', 'scene_ids.txt')
        if os.path.exists(filename):
            self.all_scene_ids = sorted(np.loadtxt(filename).astype(int))
        else:
            # Fallback for procedurally generated scenes
            self.all_scene_ids = []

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

        # load grasps
        # self.RT_grasps = {}
        # for name in self.ycb_object_names:
        #     # print('loading grasps for ', robot_name, name)
        #     self.RT_grasps[name] = load_grasps(self.data_dir, robot_name, name)
        self.reset(urdf_filename, robot_name, base_position, mobile)

    def connect(self):
        """
        Connect pybullet.
        """
        # if self._renders:
        #     self.cid = p.connect(p.GUI)
        #     if (self.cid < 0):
        #         self.cid = p.connect(p.GUI)
        #     if self.scene_type == 'shelf':
        #         p.resetDebugVisualizerCamera(
        #             2.0, -45.0, -41.0, [0.45, 0, 0.45])
        #     else:
        #         p.resetDebugVisualizerCamera(1.8, 15.0, -41.0, [0.8, 0, 0.8])
        # else:
        #     self.cid = p.connect(p.DIRECT)

        # if self._egl_render:
        #     import pkgutil
        #     egl = pkgutil.get_loader("eglRenderer")
        #     if egl:
        #         p.loadPlugin(egl.get_filename(), "_eglRendererPlugin")

        # self.connected = True
        # self.cid = p.connect(p.DIRECT)
        self.cid = p.connect(p.GUI)

    def start(self):
        p.setRealTimeSimulation(1)

    def stop(self):
        p.setRealTimeSimulation(0)

    def reset(self, urdf_filename, robot_name, base_position, mobile):

        p.resetSimulation()
        p.setTimeStep(self._timeStep)
        # p.setPhysicsEngineParameter(enableConeFriction=0)

        p.setPhysicsEngineParameter(
            # numSolverIterations=80,     # was 200
            # numSubSteps=2,              # was 4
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
            # p.changeDynamics(
            #     uid,
            #     -1,
            #     restitution=0.1,
            #     mass=0.05,
            #     spinningFriction=1.0,
            #     rollingFriction=1.0,
            #     lateralFriction=1.0,
            # )
            # p.changeDynamics(
            #     uid, -1,
            #     mass=0.1,
            #     lateralFriction=0.5,
            #     spinningFriction=0.01,
            #     rollingFriction=0.01,
            # )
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
    # def setup_scene(
    #     self,
    #     scene_id,
    #     object_list=(
    #         "003_cracker_box",
    #         "004_sugar_box",
    #         "008_pudding_box",
    #         "005_tomato_soup_can",
    #         "007_tuna_fish_can",
    #         "006_mustard_bottle",
    #         "021_bleach_cleanser",
    #         "011_banana",
    #         "040_large_marker",
    #     ),
    # ):
    #     """
    #     Sets up a scene with exactly ONE object.
    #     Object cycles with scene_id.
    #     Yaw rotates in the PyBullet (world) frame.
    #     """

    #     print(f"----------- Scene: {scene_id} -----------")

    #     # ------------------------------------------------
    #     # Clear existing objects
    #     # ------------------------------------------------
    #     for uid in getattr(self, "object_uids", []):
    #         try:
    #             p.removeBody(uid)
    #         except Exception:
    #             pass

    #     self.object_uids = []
    #     self.object_names = []
    #     self.cache_object_poses = []

    #     # ------------------------------------------------
    #     # Choose object
    #     # ------------------------------------------------
    #     assert len(object_list) > 0, "object_list cannot be empty"

    #     model_name = object_list[scene_id % len(object_list)]
    #     object_name = "object0"

    #     print(f"Spawning object: {model_name}")

    #     # ------------------------------------------------
    #     # Load mesh for height
    #     # ------------------------------------------------
    #     filename = os.path.join(
    #         self.model_dir, model_name, "textured_simple.obj")
    #     mesh = o3d.io.read_triangle_mesh(filename)
    #     _, _, l = mesh.get_axis_aligned_bounding_box().get_extent()

    #     # position = np.array([
    #     #     self.table_or_shelf_pos[0],
    #     #     self.table_or_shelf_pos[1],
    #     #     self.table_or_shelf_pos[2] + l / 2 + 0.80,
    #     # ])
    #     area_half = 0.20   # 40 cm square → ±20 cm

    #     # Bias toward robot base (assumes base is at negative X in table frame)
    #     # Shift the sampling window backward
    #     x_offset_bias = -0.15   # move object 15 cm closer to robot
    #     y_offset_bias = 0.0     # centered laterally

    #     x_noise = np.random.uniform(-area_half, area_half) + x_offset_bias
    #     y_noise = np.random.uniform(-area_half, area_half) + y_offset_bias

    #     position = np.array([
    #         self.table_or_shelf_pos[0] + x_noise,
    #         self.table_or_shelf_pos[1] + y_noise,
    #         self.table_or_shelf_pos[2] + l / 2 + 0.80,
    #     ])

    #     # ------------------------------------------------
    #     # WORLD-FRAME YAW (deterministic)
    #     # ------------------------------------------------
    #     num_yaws = 12                      # e.g. 30° resolution
    #     yaw = (scene_id % num_yaws) * (2 * np.pi / num_yaws)

    #     # PyBullet quaternion (x, y, z, w)
    #     quat = np.array([
    #         0.0,
    #         0.0,
    #         np.sin(yaw / 2.0),
    #         np.cos(yaw / 2.0),
    #     ])

    #     # ------------------------------------------------
    #     # Spawn object
    #     # ------------------------------------------------
    #     urdf_file = os.path.join(
    #         self.model_dir, model_name, "model_normalized.urdf")
    #     uid = self._add_mesh(urdf_file, position.tolist(), quat.tolist())

    #     self.object_uids.append(uid)
    #     self.object_names.append(object_name)
    #     self.cache_object_poses.append((position.copy(), quat.copy()))

    #     # ------------------------------------------------
    #     # Save metadata
    #     # ------------------------------------------------
    #     poses = np.zeros((1, 7))
    #     poses[0, :3] = position
    #     poses[0, 3:] = quat

    #     meta = {
    #         "object_names": [object_name],
    #         "model_name": model_name,
    #         "poses": poses,
    #         "yaw": float(yaw),   # ⭐ IMPORTANT
    #     }

    #     meta_f = f"meta-{scene_id:06d}.mat"
    #     filename_meta = os.path.join(
    #         self.data_dir, "final_scenes", "metadata", meta_f)
    #     os.makedirs(os.path.dirname(filename_meta), exist_ok=True)
    #     scipy.io.savemat(filename_meta, meta)

    #     print("Saved meta to", filename_meta)

    #     # ------------------------------------------------
    #     # Set pose in simulation
    #     # ------------------------------------------------
    #     self.set_object_pose(object_name, position, quat.tolist())
    #     print(object_name, position, quat)

    #     # ------------------------------------------------
    #     # Reset robot & start sim
    #     # ------------------------------------------------
    #     self.set_robot_pose(self.base_position, orn=[0, 0, 0, 1])
    #     self.start()
    #     time.sleep(2.0)

    #     # ------------------------------------------------
    #     # Cache poses
    #     # ------------------------------------------------
    #     self.meta_poses = {
    #         object_name: [position, quat]
    #     }

    #     return meta
    # def setup_scene(
    #     self,
    #     scene_id,
    #     object_list=(
    #         "003_cracker_box",
    #         "004_sugar_box",
    #         "008_pudding_box",
    #         "005_tomato_soup_can",
    #         "007_tuna_fish_can",
    #         "006_mustard_bottle",
    #         "021_bleach_cleanser",
    #         "011_banana",
    #         "040_large_marker",
    #     ),
    # ):

    #     # ------------------------------------------------
    #     # Clear existing objects
    #     # ------------------------------------------------
    #     for uid in getattr(self, "object_uids", []):
    #         try:
    #             p.removeBody(uid)
    #         except Exception:
    #             pass

    #     self.object_uids = []
    #     self.object_names = []
    #     self.cache_object_poses = []

    #     # ------------------------------------------------
    #     # Scene indexing parameters
    #     # ------------------------------------------------
    #     N_obj = len(object_list)
    #     N_yaw = 8
    #     Nx = 5
    #     Ny = 5

    #     reach_min = 0.40
    #     reach_max = 0.60

    #     y_min = -0.20
    #     y_max = 0.20

    #     total_cycle = N_obj * N_yaw * Nx * Ny

    #     sid = scene_id % total_cycle

    #     obj_idx = sid % N_obj
    #     sid //= N_obj

    #     yaw_idx = sid % N_yaw
    #     sid //= N_yaw

    #     x_idx = sid % Nx
    #     sid //= Nx

    #     y_idx = sid % Ny

    #     model_name = object_list[obj_idx]
    #     object_name = "object0"

    #     # ------------------------------------------------
    #     # Load mesh to compute height
    #     # ------------------------------------------------
    #     filename = os.path.join(
    #         self.model_dir, model_name, "textured_simple.obj"
    #     )

    #     # mesh = o3d.io.read_triangle_mesh(filename)
    #     # _, _, l = mesh.get_axis_aligned_bounding_box().get_extent()
    #     urdf_file = os.path.join(self.model_dir, model_name, "model_normalized.urdf")

    #     # Spawn temporarily at origin to measure height
    #     tmp_uid = self._add_mesh(urdf_file, [0, 0, 0], [0, 0, 0, 1])
    #     aabb_min, aabb_max = p.getAABB(tmp_uid)
    #     l = aabb_max[2] - aabb_min[2]
    #     p.removeBody(tmp_uid)
    #     # ------------------------------------------------
    #     # Deterministic grid positions
    #     # ------------------------------------------------
    #     x_vals = np.linspace(reach_min, reach_max, Nx)
    #     y_vals = np.linspace(y_min, y_max, Ny)

    #     dist_forward = x_vals[x_idx]
    #     dist_lateral = y_vals[y_idx]

    #     position = np.array([
    #         self.base_position[0] + dist_forward,
    #         self.base_position[1] + dist_lateral,
    #         self.table_or_shelf_pos[2] + l / 2 + 0.80,
    #     ])

    #     # ------------------------------------------------
    #     # Deterministic yaw
    #     # ------------------------------------------------
    #     yaw = yaw_idx * (2 * np.pi / N_yaw)

    #     quat = np.array([
    #         0.0,
    #         0.0,
    #         np.sin(yaw / 2.0),
    #         np.cos(yaw / 2.0),
    #     ])

    #     # ------------------------------------------------
    #     # Spawn object
    #     # ------------------------------------------------
    #     urdf_file = os.path.join(
    #         self.model_dir, model_name, "model_normalized.urdf"
    #     )

    #     uid = self._add_mesh(
    #         urdf_file,
    #         position.tolist(),
    #         quat.tolist(),
    #     )

    #     self.object_uids.append(uid)
    #     self.object_names.append(object_name)
    #     self.cache_object_poses.append((position.copy(), quat.copy()))

    #     # ------------------------------------------------
    #     # Save metadata
    #     # ------------------------------------------------
    #     poses = np.zeros((1, 7))
    #     poses[0, :3] = position
    #     poses[0, 3:] = quat

    #     meta = {
    #         "object_names": [object_name],
    #         "model_name": model_name,
    #         "poses": poses,
    #         "yaw": float(yaw),
    #         "grid_index": [int(x_idx), int(y_idx)],
    #     }

    #     meta_f = f"meta-{scene_id:06d}.mat"

    #     filename_meta = os.path.join(
    #         self.data_dir,
    #         "final_scenes",
    #         "metadata",
    #         meta_f,
    #     )

    #     os.makedirs(os.path.dirname(filename_meta), exist_ok=True)
    #     scipy.io.savemat(filename_meta, meta)

    #     # ------------------------------------------------
    #     # Set object + robot pose
    #     # ------------------------------------------------
    #     self.set_object_pose(object_name, position, quat.tolist())

    #     self.set_robot_pose(
    #         self.base_position,
    #         orn=[0, 0, 0, 1],
    #     )

    #     self.start()

    #     time.sleep(2.0)

    #     self.meta_poses = {
    #         object_name: [position, quat]
    #     }

    #     return meta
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
    #     self.set_robot_pose(self.base_position, orn=[0, 0, 0, 1])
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
        self,
        scene_id,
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
        rng = np.random.default_rng()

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
        self.set_robot_pose(self.base_position, orn=[0, 0, 0, 1])
        self.start()
        time.sleep(2.0)

        self.meta_poses = {"object0": [position, quat]}

        return meta
    # def setup_scene(
    #     self,
    #     scene_id,
    #     object_list=(
    #         "003_cracker_box",
    #         "004_sugar_box",
    #         "008_pudding_box",
    #         "005_tomato_soup_can",
    #         "007_tuna_fish_can",
    #         "006_mustard_bottle",
    #         "021_bleach_cleanser",
    #         "011_banana",
    #         "040_large_marker",
    #     ),
    # ):
    #     # ------------------------------------------------
    #     # Clear existing objects
    #     # ------------------------------------------------
    #     for uid in getattr(self, "object_uids", []):
    #         try:
    #             p.removeBody(uid)
    #         except Exception:
    #             pass

    #     self.object_uids = []
    #     self.object_names = []
    #     self.cache_object_poses = []

    #     # ------------------------------------------------
    #     # Balanced deterministic object + yaw indexing
    #     # ------------------------------------------------
    #     assert len(object_list) > 0, "object_list cannot be empty"

    #     N_obj = len(object_list)
    #     N_yaw = 8
    #     total_cycle = N_obj * N_yaw

    #     sid = scene_id % total_cycle
    #     obj_idx = sid % N_obj
    #     yaw_idx = (sid // N_obj) % N_yaw

    #     model_name = object_list[obj_idx]
    #     object_name = "object0"

    #     # ------------------------------------------------
    #     # Load mesh for height
    #     # ------------------------------------------------
    #     filename = os.path.join(
    #         self.model_dir, model_name, "textured_simple.obj")
    #     mesh = o3d.io.read_triangle_mesh(filename)
    #     _, _, l = mesh.get_axis_aligned_bounding_box().get_extent()

    #     # ------------------------------------------------
    #     # Randomized position biased CLOSER to robot base
    #     # ------------------------------------------------
    #     # Reach envelope: robot can comfortably reach 0.3m to 0.6m in front
    #     reach_min = 0.40   # minimum distance from base (avoid collision)
    #     reach_max = 0.60   # maximum comfortable reach

    #     # Sample distance and lateral offset randomly
    #     dist_forward = np.random.uniform(reach_min, reach_max)   # forward (x)
    #     dist_lateral = np.random.uniform(-0.20, 0.20)            # sideways (y)

    #     position = np.array([
    #         self.base_position[0] + dist_forward,
    #         self.base_position[1] + dist_lateral,
    #         self.table_or_shelf_pos[2] + l / 2 + 0.80,
    #     ])

    #     # ------------------------------------------------
    #     # Deterministic 8 yaw bins (45° resolution)
    #     # ------------------------------------------------
    #     yaw = yaw_idx * (2 * np.pi / N_yaw)
    #     quat = np.array([
    #         0.0,
    #         0.0,
    #         np.sin(yaw / 2.0),
    #         np.cos(yaw / 2.0),
    #     ])

    #     # ------------------------------------------------
    #     # Spawn object
    #     # ------------------------------------------------
    #     urdf_file = os.path.join(
    #         self.model_dir, model_name, "model_normalized.urdf")
    #     uid = self._add_mesh(urdf_file, position.tolist(), quat.tolist())

    #     self.object_uids.append(uid)
    #     self.object_names.append(object_name)
    #     self.cache_object_poses.append((position.copy(), quat.copy()))

    #     # ------------------------------------------------
    #     # Save metadata
    #     # ------------------------------------------------
    #     poses = np.zeros((1, 7))
    #     poses[0, :3] = position
    #     poses[0, 3:] = quat

    #     meta = {
    #         "object_names": [object_name],
    #         "model_name": model_name,
    #         "poses": poses,
    #         "yaw": float(yaw),
    #     }

    #     meta_f = f"meta-{scene_id:06d}.mat"
    #     filename_meta = os.path.join(
    #         self.data_dir, "final_scenes", "metadata", meta_f
    #     )
    #     os.makedirs(os.path.dirname(filename_meta), exist_ok=True)
    #     scipy.io.savemat(filename_meta, meta)

    #     # ------------------------------------------------
    #     # Set pose in simulation
    #     # ------------------------------------------------
    #     self.set_object_pose(object_name, position, quat.tolist())
    #     self.set_robot_pose(self.base_position, orn=[0, 0, 0, 1])
    #     self.start()
    #     time.sleep(2.0)

    #     self.meta_poses = {object_name: [position, quat]}

    #     return meta
    # def setup_scene(
    #     self,
    #     scene_id,
    #     object_list=(
    #         "003_cracker_box",
    #         "004_sugar_box",
    #         "008_pudding_box",
    #         "005_tomato_soup_can",
    #         "007_tuna_fish_can",
    #         "006_mustard_bottle",
    #         "021_bleach_cleanser",
    #         "011_banana",
    #         "040_large_marker",
    #     ),
    # ):
    #     """
    #     Sets up a scene with exactly ONE object.
    #     Deterministic balanced cycling over:
    #         - 9 objects
    #         - 8 yaw bins
    #         - 7x7 position grid
    #     """

    #     # print(f"----------- Scene: {scene_id} -----------")

    #     # ------------------------------------------------
    #     # Clear existing objects
    #     # ------------------------------------------------
    #     for uid in getattr(self, "object_uids", []):
    #         try:
    #             p.removeBody(uid)
    #         except Exception:
    #             pass

    #     self.object_uids = []
    #     self.object_names = []
    #     self.cache_object_poses = []

    #     # ------------------------------------------------
    #     # Balanced deterministic indexing
    #     # ------------------------------------------------
    #     assert len(object_list) > 0, "object_list cannot be empty"

    #     N_obj = len(object_list)
    #     N_yaw = 8
    #     N_x = 7
    #     N_y = 7

    #     scenes_per_obj = N_yaw * N_x * N_y
    #     total_cycle = N_obj * scenes_per_obj

    #     sid = scene_id % total_cycle

    #     obj_idx = sid % N_obj
    #     yaw_idx = (sid // N_obj) % N_yaw
    #     x_idx = (sid // (N_obj * N_yaw)) % N_x
    #     y_idx = (sid // (N_obj * N_yaw * N_x)) % N_y

    #     model_name = object_list[obj_idx]
    #     object_name = "object0"

    #     # print(f"Spawning object: {model_name}")

    #     # ------------------------------------------------
    #     # Load mesh for height
    #     # ------------------------------------------------
    #     filename = os.path.join(
    #         self.model_dir, model_name, "textured_simple.obj"
    #     )
    #     mesh = o3d.io.read_triangle_mesh(filename)
    #     _, _, l = mesh.get_axis_aligned_bounding_box().get_extent()

    #     # ------------------------------------------------
    #     # Uniform 7x7 grid sampling (±20 cm area)
    #     # ------------------------------------------------
    #     area_half = 0.20
    #     x_offset_bias = -0.15
    #     y_offset_bias = 0.0

    #     grid_x = np.linspace(-area_half, area_half, N_x)
    #     grid_y = np.linspace(-area_half, area_half, N_y)

    #     x_noise = grid_x[x_idx] + x_offset_bias
    #     y_noise = grid_y[y_idx] + y_offset_bias

    #     # Optional small jitter (recommended)
    #     x_noise += np.random.uniform(-0.01, 0.01)
    #     y_noise += np.random.uniform(-0.01, 0.01)

    #     position = np.array([
    #         self.table_or_shelf_pos[0] + x_noise,
    #         self.table_or_shelf_pos[1] + y_noise,
    #         self.table_or_shelf_pos[2] + l / 2 + 0.80,
    #     ])

    #     # ------------------------------------------------
    #     # Deterministic 8 yaw bins (45° resolution)
    #     # ------------------------------------------------
    #     yaw = yaw_idx * (2 * np.pi / N_yaw)

    #     quat = np.array([
    #         0.0,
    #         0.0,
    #         np.sin(yaw / 2.0),
    #         np.cos(yaw / 2.0),
    #     ])

    #     # ------------------------------------------------
    #     # Spawn object
    #     # ------------------------------------------------
    #     urdf_file = os.path.join(
    #         self.model_dir, model_name, "model_normalized.urdf"
    #     )

    #     uid = self._add_mesh(urdf_file, position.tolist(), quat.tolist())

    #     self.object_uids.append(uid)
    #     self.object_names.append(object_name)
    #     self.cache_object_poses.append((position.copy(), quat.copy()))

    #     # ------------------------------------------------
    #     # Save metadata (UNCHANGED FORMAT)
    #     # ------------------------------------------------
    #     poses = np.zeros((1, 7))
    #     poses[0, :3] = position
    #     poses[0, 3:] = quat

    #     meta = {
    #         "object_names": [object_name],
    #         "model_name": model_name,
    #         "poses": poses,
    #         "yaw": float(yaw),
    #     }

    #     meta_f = f"meta-{scene_id:06d}.mat"
    #     filename_meta = os.path.join(
    #         self.data_dir, "final_scenes", "metadata", meta_f
    #     )
    #     os.makedirs(os.path.dirname(filename_meta), exist_ok=True)
    #     scipy.io.savemat(filename_meta, meta)

    #     # print("Saved meta to", filename_meta)

    #     # ------------------------------------------------
    #     # Set pose in simulation
    #     # ------------------------------------------------
    #     self.set_object_pose(object_name, position, quat.tolist())
    #     # print(object_name, position, quat)

    #     # ------------------------------------------------
    #     # Reset robot & start sim
    #     # ------------------------------------------------
    #     self.set_robot_pose(self.base_position, orn=[0, 0, 0, 1])
    #     self.start()
    #     time.sleep(2.0)

    #     # ------------------------------------------------
    #     # Cache poses
    #     # ------------------------------------------------
    #     self.meta_poses = {
    #         object_name: [position, quat]
    #     }

    #     return meta

    # def setup_scene(
    #     self,
    #     scene_id,
    #     object_list=None,   # not used anymore, kept for compatibility
    # ):
    #     """
    #     Sets up a scene with exactly ONE random primitive object.
    #     Shape cycles with scene_id.
    #     Yaw rotates in world frame.
    #     """

    #     print(f"----------- Scene: {scene_id} -----------")

    #     # ------------------------------------------------
    #     # Clear existing objects
    #     # ------------------------------------------------
    #     for uid in getattr(self, "object_uids", []):
    #         try:
    #             p.removeBody(uid)
    #         except Exception:
    #             pass

    #     self.object_uids = []
    #     self.object_names = []
    #     self.cache_object_poses = []

    #     object_name = "object0"

    #     # ------------------------------------------------
    #     # Choose primitive type
    #     # ------------------------------------------------
    #     primitive_types = ["box", "cylinder", "sphere"]
    #     shape_type = primitive_types[scene_id % len(primitive_types)]

    #     print(f"Spawning primitive: {shape_type}")
    #     shape_type = "cylinder"
    #     # ------------------------------------------------
    #     # Random dimensions
    #     # ------------------------------------------------
    #     if shape_type == "box":
    #         half_extents = np.random.uniform(0.03, 0.06, size=3)
    #         collision = p.createCollisionShape(
    #             p.GEOM_BOX,
    #             halfExtents=half_extents.tolist()
    #         )
    #         visual = p.createVisualShape(
    #             p.GEOM_BOX,
    #             halfExtents=half_extents.tolist(),
    #             rgbaColor=[0.8, 0.3, 0.3, 1]
    #         )
    #         height = half_extents[2] * 2

    #     elif shape_type == "cylinder":
    #         radius = np.random.uniform(0.025, 0.027)
    #         height = np.random.uniform(0.10, 0.12)
    #         collision = p.createCollisionShape(
    #             p.GEOM_CYLINDER,
    #             radius=radius,
    #             height=height
    #         )
    #         visual = p.createVisualShape(
    #             p.GEOM_CYLINDER,
    #             radius=radius,
    #             length=height,
    #             rgbaColor=[0.3, 0.8, 0.3, 1]
    #         )

    #     elif shape_type == "sphere":
    #         radius = np.random.uniform(0.03, 0.031)
    #         collision = p.createCollisionShape(
    #             p.GEOM_SPHERE,
    #             radius=radius
    #         )
    #         visual = p.createVisualShape(
    #             p.GEOM_SPHERE,
    #             radius=radius,
    #             rgbaColor=[0.3, 0.3, 0.8, 1]
    #         )
    #         height = radius * 2

    #     # ------------------------------------------------
    #     # Random XY placement (biased toward robot)
    #     # ------------------------------------------------
    #     area_half = 0.20
    #     x_offset_bias = -0.15
    #     y_offset_bias = 0.0

    #     x_noise = np.random.uniform(-area_half, area_half) + x_offset_bias
    #     y_noise = np.random.uniform(-area_half, area_half) + y_offset_bias

    #     position = np.array([
    #         self.table_or_shelf_pos[0] + x_noise,
    #         self.table_or_shelf_pos[1] + y_noise,
    #         self.table_or_shelf_pos[2] + height / 2 + 0.80,
    #     ])

    #     # ------------------------------------------------
    #     # WORLD-FRAME YAW
    #     # ------------------------------------------------
    #     num_yaws = 12
    #     yaw = (scene_id % num_yaws) * (2 * np.pi / num_yaws)

    #     quat = np.array([
    #         0.0,
    #         0.0,
    #         np.sin(yaw / 2.0),
    #         np.cos(yaw / 2.0),
    #     ])

    #     # ------------------------------------------------
    #     # Create body
    #     # ------------------------------------------------
    #     uid = p.createMultiBody(
    #         baseMass=0.2,
    #         baseCollisionShapeIndex=collision,
    #         baseVisualShapeIndex=visual,
    #         basePosition=position.tolist(),
    #         baseOrientation=quat.tolist()
    #     )

    #     self.object_uids.append(uid)
    #     self.object_names.append(object_name)
    #     self.cache_object_poses.append((position.copy(), quat.copy()))

    #     # ------------------------------------------------
    #     # Save metadata (same format as before)
    #     # ------------------------------------------------
    #     poses = np.zeros((1, 7))
    #     poses[0, :3] = position
    #     poses[0, 3:] = quat

    #     meta = {
    #         "object_names": [object_name],
    #         "model_name": shape_type,
    #         "poses": poses,
    #         "yaw": float(yaw),
    #     }

    #     meta_f = f"meta-{scene_id:06d}.mat"
    #     filename_meta = os.path.join(
    #         self.data_dir, "final_scenes", "metadata", meta_f)
    #     os.makedirs(os.path.dirname(filename_meta), exist_ok=True)
    #     scipy.io.savemat(filename_meta, meta)

    #     print("Saved meta to", filename_meta)

    #     # ------------------------------------------------
    #     # Set pose in simulation
    #     # ------------------------------------------------
    #     self.set_object_pose(object_name, position, quat.tolist())

    #     # ------------------------------------------------
    #     # Reset robot & start sim
    #     # ------------------------------------------------
    #     self.set_robot_pose(self.base_position, orn=[0, 0, 0, 1])
    #     self.start()
    #     time.sleep(2.0)

    #     self.meta_poses = {
    #         object_name: [position, quat]
    #     }

    #     return meta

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

    def get_camera_view(self):
        """
        Get camera view from the robot
        """
        cam_view_matrix, cam_pose = self.robot.get_camera_pose()

        fov = 45
        aspect = float(self._window_width) / (self._window_height)
        z_near = 0.1
        z_far = 10
        proj_matrix = p.computeProjectionMatrixFOV(
            fov, aspect, z_near, z_far
        )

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
        intrinsic_matrix = projection_to_intrinsics(
            proj_matrix, self._window_width, self._window_height)
        # self.visualize_data(rgba, depth, mask, depth_pc)
        return rgba, depth, mask, cam_pose, intrinsic_matrix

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
    urdf_filename = '/home/keerthi/GraspTrajOpt/data/robots/fetch/fetch.urdf'

    # create the table environment
    env = SceneReplicaEnv(urdf_filename, data_dir,
                          robot_name, scene_type, mobile=True)
    for scene_id in [36, 84, 68, 10, 77, 148, 48, 25, 104, 38, 27, 122, 141, 65, 39, 83, 130, 161, 33, 56]:
        env.start()
        env.robot.move_to_xy(x_delta=2.0, y_delta=0.0)
        env.setup_scene(scene_id)
        rgba, depth, mask, cam_pose, intrinsic_matrix = env.get_observation()
        input('next scene?')
