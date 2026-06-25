"""
evaluate_grasp_record.py
------------------------
Saves exactly VIDEOS_PER_OBJECT successful grasp videos per object.

Frames are buffered in RAM; only confirmed successes are flushed to disk.

Table rectangle overlay:
  p.addUserDebugLine is invisible to getCameraImage in DIRECT/ER_TINY_RENDERER
  mode.  Instead we project the 3-D rectangle corners through the same view +
  projection matrices and draw the lines directly onto each BGR frame with
  cv2.line — guaranteed visible regardless of renderer or gui mode.
"""

import wandb
import spatialmath.base as smb
from spatialmath import SE3
import roboticstoolbox as rtb
from scipy.spatial.transform import Rotation
import torch
import diffuser.utils as utils
import diffuser.datasets as datasets
from diffuser.guides.policies import Policy
from scipy.spatial import cKDTree
from transforms3d.quaternions import mat2quat
from gto.utils import *
from gto.gto_models import GTORobotModel
from mesh_to_sdf.depth_point_cloud import DepthPointCloud
from utils import *
from pybullet_scenereplica import SceneReplicaEnv
from scipy.interpolate import CubicSpline
import sys
import numpy as np
import pybullet as p
import os
import cv2
import matplotlib
matplotlib.use('Agg')

# ── Diffusion model setup ────────────────────────────────────────────────────


class Parser(utils.Parser):
    dataset: str = 'diverse_traj_removed_inconsistencies'
    config: str = 'ablations.config.config'


args_diff = Parser().parse_args('plan')

# ── Objects ──────────────────────────────────────────────────────────────────

TRAIN_OBJECTS = [
    "003_cracker_box",
    "004_sugar_box",
    "005_tomato_soup_can",
    "006_mustard_bottle",
    "021_bleach_cleanser",
    "011_banana",
    "040_large_marker",
]
TEST_OBJECTS = [
    "010_potted_meat_can",
    "024_bowl",
    "025_mug",
    "035_power_drill",
    "037_scissors",
    "052_extra_large_clamp",
]

VIDEOS_PER_OBJECT = 30
MAX_TRIALS = 200
XYZ_MIN = np.array([-0.40, -0.25, 0.75])
XYZ_MAX = np.array([0.10,  0.25, 1.10])
OUTPUT_DIR = os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "recorded_trials")

PANDA_HOME_Q = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
GRIPPER_OPEN = 0.04

VIDEO_W = 640
VIDEO_H = 480
VIDEO_FPS = 24

# Rectangle on the table (world XY, z filled in at runtime)
RECT_X = (0.4, 0.6)
RECT_Y = (-0.2, 0.2)


# ── 2-D rectangle overlay ─────────────────────────────────────────────────────

def _project_point(world_xyz, view_flat, proj_flat, w, h):
    """
    Project a 3-D world point to integer pixel (px, py).
    PyBullet returns matrices in column-major order, so we reshape + transpose.
    """
    V = np.array(view_flat).reshape(4, 4).T
    P = np.array(proj_flat).reshape(4, 4).T

    pw = np.array([*world_xyz, 1.0])
    clip = P @ V @ pw
    ndc_x = clip[0] / clip[3]
    ndc_y = clip[1] / clip[3]

    px = int((ndc_x + 1.0) * 0.5 * w)
    py = int((1.0 - ndc_y) * 0.5 * h)
    return (px, py)


def _draw_rect_overlay(bgr_frame, view_flat, proj_flat, table_z):
    """
    Draw the 4-sided black rectangle directly onto bgr_frame (in-place).
    Corners in world space:
        X: RECT_X[0] → RECT_X[1]
        Y: RECT_Y[0] → RECT_Y[1]
        Z: table_z + 2 mm  (avoids z-fighting with table mesh in projection)
    """
    z = table_z + 0.002
    h, w = bgr_frame.shape[:2]

    corners_3d = [
        [RECT_X[0], RECT_Y[0], z],
        [RECT_X[1], RECT_Y[0], z],
        [RECT_X[1], RECT_Y[1], z],
        [RECT_X[0], RECT_Y[1], z],
    ]

    pixels = [_project_point(c, view_flat, proj_flat, w, h)
              for c in corners_3d]

    # for i in range(4):
    #     cv2.line(
    #         bgr_frame,
    #         pixels[i],
    #         pixels[(i + 1) % 4],
    #         color=(0, 0, 0),        # black in BGR
    #         thickness=1,
    #         lineType=cv2.LINE_AA,
    #     )
    overlay = bgr_frame.copy()

    for i in range(4):

        p1 = np.array(pixels[i], dtype=np.float32)
        p2 = np.array(pixels[(i + 1) % 4], dtype=np.float32)

        line_len = np.linalg.norm(p2 - p1)

        dash_len = 12
        gap_len = 8

        direction = (p2 - p1) / line_len

        dist = 0

        while dist < line_len:

            start = p1 + direction * dist
            end = p1 + direction * min(dist + dash_len, line_len)

            cv2.line(
                overlay,
                tuple(start.astype(int)),
                tuple(end.astype(int)),
                color=(40, 40, 40),   # dark gray
                thickness=2,
                lineType=cv2.LINE_AA,
            )

            dist += dash_len + gap_len

    # ------------------------------------------------------------
    # Alpha blend for transparency
    # ------------------------------------------------------------

    alpha = 0.55

    cv2.addWeighted(
        overlay,
        alpha,
        bgr_frame,
        1 - alpha,
        0,
        bgr_frame
    )

# ── Frame buffer ──────────────────────────────────────────────────────────────


class FrameBuffer:
    """
    Buffers BGR frames in RAM during a trial.

    Two capture paths — both call _store() which draws the rectangle overlay
    before appending to the list:

      1. env.write_video_frame() is monkey-patched to call self._capture(),
         which renders a fresh getCameraImage and stores it.

      2. execute_plan(video_writer=buf.fake_writer()) feeds each frame through
         _FakeWriter.write(), which also calls _store().

    On success  → flush(path) writes all frames to an MP4.
    On failure  → discard() drops the list with no disk I/O.
    """

    def __init__(self, env):
        self._env = env
        self._frames: list[np.ndarray] = []
        self._table_z: float = 0.75

    def set_table_z(self, z: float):
        self._table_z = z

    # ── internal: overlay + store ─────────────────────────────────────────────
    def _store(self, bgr: np.ndarray):
        _draw_rect_overlay(
            bgr,
            self._env._view_matrix,
            self._env._proj_matrix,
            self._table_z,
        )
        self._frames.append(bgr)

    # ── path 1: called when env.write_video_frame() is invoked ───────────────
    def _capture(self):
        _, _, rgba, _, _ = p.getCameraImage(
            width=self._env._window_width,
            height=self._env._window_height,
            viewMatrix=self._env._view_matrix,
            projectionMatrix=self._env._proj_matrix,
            physicsClientId=self._env.cid,
        )
        bgr = cv2.cvtColor(
            np.array(rgba, dtype=np.uint8).reshape(
                self._env._window_height, self._env._window_width, 4),
            cv2.COLOR_RGBA2BGR,
        )
        self._store(bgr)

    # ── path 2: fake VideoWriter for execute_plan(video_writer=...) ──────────
    # execute_plan does: video_writer.write(rgba[:,:,[2,1,0]].astype(uint8))
    # which is already BGR — pass straight to _store.
    class _FakeWriter:
        def __init__(self, buf):
            self._buf = buf

        def write(self, bgr_frame):
            self._buf._store(bgr_frame.copy())

        def release(self):
            pass

    def fake_writer(self):
        return self._FakeWriter(self)

    # ── monkey-patch env.write_video_frame ───────────────────────────────────
    def attach(self):
        self._frames = []
        self._orig = self._env.write_video_frame
        buf = self
        self._env.write_video_frame = lambda _vw=None: buf._capture()

    def detach(self):
        self._env.write_video_frame = self._orig

    # ── output ────────────────────────────────────────────────────────────────
    def flush(self, path: str):
        if not self._frames:
            print(f"  [buf] no frames — skipping {path}")
            return
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        vw = cv2.VideoWriter(path, fourcc, VIDEO_FPS, (VIDEO_W, VIDEO_H))
        for f in self._frames:
            vw.write(f)
        vw.release()
        print(f"  [buf] {len(self._frames)} frames → {path}")

    def discard(self):
        self._frames = []


# ── Helpers ──────────────────────────────────────────────────────────────────

def pose_to_transform(pos, ori):
    rot_matrix = np.array(p.getMatrixFromQuaternion(ori)).reshape(3, 3)
    tf = np.eye(4)
    tf[:3, :3] = rot_matrix
    tf[:3, 3] = np.array(pos)
    return tf


def _set_recording_camera(env):
    """
    yaw=90   → camera looks along -X world axis
    pitch=-10 → 10° downward tilt
    eye at roughly (2, 0, 1)
    """
    env._view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0.0, 0.0, 0.8],
        distance=2.0,
        yaw=90.0,
        pitch=-30.0,
        roll=0.0,
        upAxisIndex=2,
    )
    env._proj_matrix = p.computeProjectionMatrixFOV(
        fov=60.0,
        aspect=VIDEO_W / VIDEO_H,
        nearVal=0.01,
        farVal=10.0,
    )


def _reset_to_home(env, panda_rtb):
    q_home = list(PANDA_HOME_Q) + [GRIPPER_OPEN, GRIPPER_OPEN]
    env.step(q_home)
    for _ in range(200):
        p.stepSimulation()
    env.robot.retract()
    for _ in range(100):
        p.stepSimulation()


def _wait_for_object_to_settle(uid, max_steps=800, vel_tol=0.005):
    for _ in range(max_steps):
        p.stepSimulation()
        lin_vel, ang_vel = p.getBaseVelocity(uid)
        if (np.linalg.norm(lin_vel) < vel_tol and
                np.linalg.norm(ang_vel) < vel_tol):
            break


OOD_PROBABILITY = 0.3
# ── Per-object evaluation ─────────────────────────────────────────────────────


def evaluate_object(obj, env, robot, panda, policy, cfg, tf_base):

    xyz_min, xyz_max = XYZ_MIN, XYZ_MAX
    obj_tag = obj.replace('/', '_')
    obj_out_dir = os.path.join(OUTPUT_DIR, obj_tag)
    os.makedirs(obj_out_dir, exist_ok=True)

    buf = FrameBuffer(env)
    saved = 0
    trial = 0

    while saved < VIDEOS_PER_OBJECT and trial < MAX_TRIALS:
        trial += 1
        meta = env.setup_scene(obj)
        target_object = meta["object_names"][0]
        uid = env.object_uids[env.object_names.index(target_object)]
        # ── 1. Spawn & settle ─────────────────────────────────────────────────
        is_ood = np.random.rand() < OOD_PROBABILITY

        if is_ood:

            # ---------------- OOD REGION ----------------

            while True:

                x = np.random.uniform(0.3, 0.7)
                y = np.random.uniform(-0.4, 0.4)

                inside_train = (
                    0.4 <= x <= 0.6 and
                    -0.2 <= y <= 0.2
                )

                if not inside_train:
                    break

        else:

            # ---------------- TRAIN REGION ----------------

            x = np.random.uniform(0.4, 0.6)
            y = np.random.uniform(-0.2, 0.2)

        # ------------------------------------------------------------
        # Random orientation
        # ------------------------------------------------------------

        yaw = np.random.uniform(-np.pi, np.pi)

        quat = p.getQuaternionFromEuler([0, 0, yaw])

        uid = env.object_uids[
            env.object_names.index(meta["object_names"][0])
        ]

        p.resetBasePositionAndOrientation(
            uid,
            [x, y, env.table_height + 0.1],
            quat
        )

        # let object settle
        for _ in range(300):
            p.stepSimulation()

        _wait_for_object_to_settle(uid)
        obj_pos_settled, _ = p.getBasePositionAndOrientation(uid)
        settled_z = obj_pos_settled[2]

        # Tell the buffer what z to use when projecting the rectangle
        buf.set_table_z(env.table_height)

        # ── 2. Home before observation ────────────────────────────────────────
        _reset_to_home(env, panda)
        rgba, depth, mask, cam_pose, intrinsic_matrix = env.get_observation()

        p.changeVisualShape(uid, -1, rgbaColor=[1, 0, 0, 1])
        target_mask = mask == uid
        exclude_uid = uid

        n_valid = int(np.sum(depth[target_mask] < cfg['depth_threshold']))
        if not target_mask.any() or n_valid == 0:
            print(f"  [{obj}] trial {trial:03d}  SKIP  "
                  f"saved={saved}/{VIDEOS_PER_OBJECT}")
            _reset_to_home(env, panda)
            continue

        # ── 3. Point clouds ───────────────────────────────────────────────────
        other_mask = np.isin(
            mask, [u for u in env.object_uids if u != exclude_uid])

        depth_obstacle = depth.copy()
        depth_obstacle[~target_mask] = cfg['depth_threshold']
        depth_pc_object = DepthPointCloud(
            depth_obstacle, intrinsic_matrix, cam_pose,
            target_mask=other_mask, threshold=cfg['depth_threshold'])

        depth_obstacle = depth.copy()
        depth_obstacle[target_mask] = cfg['depth_threshold']
        depth_pc_obstacle = DepthPointCloud(
            depth_obstacle, intrinsic_matrix, cam_pose,
            target_mask, threshold=cfg['depth_threshold'])

        depth_pc = DepthPointCloud(
            depth, intrinsic_matrix, cam_pose,
            target_mask=None, threshold=cfg['depth_threshold'])

        robot.setup_points_field(depth_pc.points)
        world_points = robot.workspace_points
        sdf_cost_obstacle = depth_pc_obstacle.get_sdf_cost(world_points)
        object_point_cloud = np.array(
            depth_pc_object.get_random_surface_points(300))
        sdf_cost_all = depth_pc.get_sdf_cost(world_points)

        # ── Set recording camera then attach buffer ───────────────────────────
        # Must happen before any buf.fake_writer() or write_video_frame() calls.
        _set_recording_camera(env)
        buf.attach()

        try:
            # ── 4. Diffusion conditioning ─────────────────────────────────────
            q = env.robot.q()
            T_ee_base = robot.get_panda_grasp_pose(q)
            T_world = tf_base @ T_ee_base
            R_start = T_world[:3, :3]
            xyz_start = T_world[:3, 3]

            xyz_start_norm = 2*(xyz_start - xyz_min)/(xyz_max - xyz_min) - 1
            state_start = np.concatenate(
                [R_start.reshape(-1), xyz_start_norm[2:3], xyz_start_norm[:2]])

            xyz_obj = object_point_cloud.mean(axis=0)
            xyz_end_norm = 2*(xyz_obj - xyz_min)/(xyz_max - xyz_min) - 1
            state_end = np.concatenate(
                [np.eye(3).reshape(-1), xyz_end_norm[2:3], xyz_end_norm[:2]])

            cond = {0: state_start, 48: state_end}

            object_point_cloud_norm = (
                2 * (object_point_cloud - xyz_min) / (xyz_max - xyz_min) - 1)
            global_cond = torch.tensor(
                object_point_cloud_norm, dtype=torch.float32)
            global_cond = global_cond.unsqueeze(0).permute(0, 2, 1)

            # ── 5. Sample trajectory ──────────────────────────────────────────
            policy.diffusion_model.model.eval()
            action, samples = policy(cond, global_cond, batch_size=10)

            traj = samples.actions[0]
            q_current = np.array(env.robot.q())[:7]
            q_waypoints = []

            for t_step in range(traj.shape[0] - 1):
                state = traj[t_step]
                z, x, y = state[9:]
                xyz_norm = np.array([x, y, z])
                xyz = (xyz_norm + 1) / 2 * (xyz_max - xyz_min) + xyz_min

                R_mat = state[:9].reshape(3, 3)
                U, _, Vt = np.linalg.svd(R_mat)
                det_corr = np.linalg.det(U @ Vt)
                R_mat = U @ np.diag([1, 1, det_corr]) @ Vt

                T_world_wp = np.eye(4)
                T_world_wp[:3, :3] = R_mat
                T_world_wp[:3, 3] = xyz

                T_base_world = np.eye(4)
                T_base_world[:3, 3] = env.base_position
                T_mid_base = np.linalg.inv(T_base_world) @ T_world_wp
                T_ee = T_mid_base @ robot.T_mid_to_hand

                R_ee = T_ee[:3, :3]
                t_ee = T_ee[:3, 3]
                R_norm = smb.trnorm(R_ee)
                T_target = SE3.Rt(R_norm, t_ee, check=True)

                q_new, success, *_ = panda.ik_LM(
                    T_target, q0=q_current,
                    ilimit=30, slimit=100, tol=1e-6, method="chan", k=0.1)

                q_current = q_new if success else q_current
                q_waypoints.append(q_current.copy())

            # ── 6. Interpolation ──────────────────────────────────────────────
            q_waypoints = np.array(q_waypoints)
            N = q_waypoints.shape[0]
            t_orig = np.linspace(0, 1, N)
            n_smooth = max(50, N * 3)
            t_smooth = np.linspace(0, 1, n_smooth)

            cs = CubicSpline(t_orig, q_waypoints, bc_type='clamped')
            q_smooth = np.clip(cs(t_smooth), panda.qlim[0], panda.qlim[1])

            fingers = np.full((n_smooth, 2), GRIPPER_OPEN)
            q_traj = np.hstack([q_smooth, fingers]).T

            # ── 7. Execute approach — frames buffered via fake_writer ──────────
            env.execute_plan(q_traj, video_writer=buf.fake_writer())

            # Close gripper + hold frames
            env.robot.close_gripper()
            for _ in range(3):
                for _ in range(20):
                    p.stepSimulation()
                env.write_video_frame()   # patched → buf._capture()

            # ── 8. Jacobian lift ──────────────────────────────────────────────
            v_desired = np.array([0, 0, 0.05, 0, 0, 0])
            q_current = np.array(env.robot.q())[:7]
            lift_steps = 100
            q_lift = np.zeros((lift_steps, 7))
            q_lift[0] = q_current

            for i in range(lift_steps - 1):
                J = panda.jacob0(q_lift[i], end='panda_hand')[:, :7]
                lam = 0.01
                J_T = J.T
                qdot = J_T @ np.linalg.solve(
                    J @ J_T + lam**2 * np.eye(6), v_desired)
                qdot = np.clip(qdot, -1.5, 1.5)
                q_next = np.clip(q_lift[i] + qdot * 0.02,
                                 panda.qlim[0], panda.qlim[1])
                q_lift[i+1] = q_next

            q_full = np.hstack([q_lift, np.zeros((lift_steps, 2))]).T
            env.execute_plan(q_full, video_writer=buf.fake_writer())

            # Hold so lifted object is clearly visible
            for _ in range(10):
                for _ in range(24):
                    p.stepSimulation()
                env.write_video_frame()   # patched → buf._capture()

            # ── 9. Success check — BEFORE any disk write ──────────────────────
            obj_pos_now, _ = p.getBasePositionAndOrientation(
                env.object_uids[env.object_names.index(target_object)])
            success_flag = obj_pos_now[2] >= settled_z + 0.07

            print(f"  [{obj}] trial {trial:03d}  "
                  f"{'SUCCESS' if success_flag else 'FAIL  '}  "
                  f"obj_z={obj_pos_now[2]:.3f}  settled_z={settled_z:.3f}  "
                  f"saved={saved}/{VIDEOS_PER_OBJECT}")

            # ── 10. Flush only on success ─────────────────────────────────────
            region_tag = "ood" if is_ood else "train"
            if success_flag:
                saved += 1
                wandb.log({
                    "videos_saved_total": saved,
                    "trial": trial,
                    "success": 1,
                    "is_ood": int(is_ood),
                    "object": obj,
                })
                # out_path = os.path.join(
                #     obj_out_dir, f"success_{saved:02d}_trial{trial:03d}.mp4")
                out_path = os.path.join(
                    obj_out_dir,
                    f"{region_tag}_success_{saved:02d}_trial{trial:03d}.mp4"
                )
                buf.flush(out_path)
            else:
                wandb.log({
                    "videos_saved_total": saved,
                    "trial": trial,
                    "success": 0,
                    "is_ood": int(is_ood),
                    "object": obj,
                })
                buf.discard()

        except Exception as e:
            print(f"  [{obj}] trial {trial:03d}  ERROR: {e}")
            buf.discard()

        finally:
            buf.detach()
            _reset_to_home(env, panda)
    
    if saved < VIDEOS_PER_OBJECT:
        print(f"  [{obj}] WARNING: only {saved}/{VIDEOS_PER_OBJECT} videos "
              f"after {trial} trials.")
    else:
        print(f"  [{obj}] done — {saved} videos in {trial} trials.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    wandb.init(
        project="grasp-video-recording",
        name="video_generation",
        config={
            "videos_per_object": VIDEOS_PER_OBJECT,
            "ood_probability": OOD_PROBABILITY,
            "train_objects": TRAIN_OBJECTS,
            "test_objects": TEST_OBJECTS,
        }
    )

    diffusion_experiment = utils.load_diffusion(
        args_diff.logbase, args_diff.dataset,
        args_diff.diffusion_loadpath, epoch=args_diff.diffusion_epoch)
    diffusion = diffusion_experiment.ema
    dataset = diffusion_experiment.dataset
    policy = Policy(diffusion, None)

    robot_name = args_diff.robot
    scene_type = 'tabletop'

    root_dir = get_root_dir()
    config_file = os.path.join(
        root_dir, 'data', 'configs', f'{robot_name}.yaml')
    if not os.path.exists(config_file):
        print(f'robot {robot_name} not supported', config_file)
        sys.exit(1)

    cfg = load_yaml(config_file)['robot_cfg']

    robot_model_dir = os.path.join(
        root_dir, 'data', 'robots', cfg['robot_name'])
    urdf_filename = os.path.join(root_dir, cfg['urdf_robot_path'])

    robot = GTORobotModel(
        robot_model_dir, urdf_filename=urdf_filename,
        time_derivs=[0, 1],
        param_joints=cfg['param_joints'],
        collision_link_names=cfg['collision_link_names'])

    data_dir = "/home/keerthi/GraspTrajOpt/scenereplica_data"
    env = SceneReplicaEnv(urdf_filename, data_dir,
                          robot_name, scene_type, gui=False)

    base_pos, base_ori = p.getBasePositionAndOrientation(env.robot._id)
    tf_base = pose_to_transform(base_pos, base_ori)

    panda = rtb.models.Panda()

    print("\n" + "="*60)
    print(f"TRAIN OBJECTS  (target: {VIDEOS_PER_OBJECT} videos each)")
    print("="*60)
    for obj in TRAIN_OBJECTS:
        print(f"\n>>> {obj}")
        evaluate_object(obj, env, robot, panda, policy, cfg, tf_base)

    print("\n" + "="*60)
    print(f"TEST OBJECTS  (target: {VIDEOS_PER_OBJECT} videos each)")
    print("="*60)
    for obj in TEST_OBJECTS:
        print(f"\n>>> {obj}")
        evaluate_object(obj, env, robot, panda, policy, cfg, tf_base)

    print(
        f"\nDone. Videos in: {OUTPUT_DIR}/<object_name>/success_NN_trialNNN.mp4")


if __name__ == '__main__':
    main()
