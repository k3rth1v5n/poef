import os
import sys
import time
import datetime
import numpy as np
import pybullet as p
import argparse
import json
import matplotlib.pyplot as plt
from pybullet_api import Fetch, Panda
from pybullet_scenereplica_hardware_camera import SceneReplicaEnv
from utils import *
import _init_paths
from mesh_to_sdf.depth_point_cloud import DepthPointCloud
# from optas.visualize import Visualizer
from gto.gto_models import GTORobotModel
from gto.gto_planner import GTOPlanner
from gto.ik_solver import IKSolver
from gto.utils import *
from transforms3d.quaternions import mat2quat
from scipy.spatial import cKDTree
import contextlib
import io
from tqdm import tqdm


def load_grasps(data_dir, robot_name, model,  object_list=(
    "003_cracker_box",
    "004_sugar_box",
    "005_tomato_soup_can",
    "007_tuna_fish_can",
    "006_mustard_bottle",
    "021_bleach_cleanser",
    "011_banana",
    "040_large_marker",
)):
    """
    Load grasps for objects defined in object_list.

    Args:
        data_dir (str): dataset root
        robot_name (str): 'fetch' or 'panda'
        model (str): object name (e.g. '005_tomato_soup_can')
        object_list (list[str]): allowed object names
    """

    # --------------------------------------------------
    # Dataset object gating
    # --------------------------------------------------
    if model not in object_list:
        raise ValueError(
            f"Object '{model}' not part of dataset. "
            f"Allowed objects: {object_list}"
        )

    # --------------------------------------------------
    # Load grasps
    # --------------------------------------------------
    if 'fetch' in robot_name:
        grasp_dir = os.path.join(data_dir, "grasp_data", "refined_grasps")
        grasp_file = os.path.join(
            grasp_dir, f"fetch_gripper-{model}.json"
        )

        if not os.path.exists(grasp_file):
            raise FileNotFoundError(grasp_file)

        RT_grasps = parse_grasps(grasp_file)

    elif robot_name == 'panda':
        grasp_dir = os.path.join(data_dir, "grasp_data", "panda_simulated")
        grasp_file = os.path.join(grasp_dir, f"{model}.npy")

        if not os.path.exists(grasp_file):
            raise FileNotFoundError(grasp_file)

        try:
            simulator_grasp = np.load(grasp_file, allow_pickle=True)
            RT_grasps = simulator_grasp.item()["transforms"]
        except Exception:
            simulator_grasp = np.load(
                grasp_file,
                allow_pickle=True,
                fix_imports=True,
                encoding="bytes",
            )
            RT_grasps = simulator_grasp.item()[b"transforms"]

        # Frame correction
        RT_grasps = RT_grasps @ np.array(rotZ(np.pi / 2))

    else:
        raise ValueError(f"Unsupported robot: {robot_name}")

    return RT_grasps


def make_args():
    parser = argparse.ArgumentParser(
        description="Generate grid and spawn objects", add_help=True
    )

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_data_dir = os.path.join(repo_root, "scenereplica_data")

    parser.add_argument("-d", "--data_dir", type=str, default=default_data_dir)
    parser.add_argument("-r", "--robot", type=str, default="panda")
    parser.add_argument("-s", "--scene_id", type=int, default=-1)
    parser.add_argument("-t", "--scene_type", type=str, default="tabletop")
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument("--start", type=int, default=0)       # ← NEW
    parser.add_argument("--end",   type=int, default=2520)    # ← NEW
    parser.add_argument("-o", "--out_dir", type=str, default="poef_dataset_v1", help="Path to the output directory")
    parser.add_argument("-pc","--point_cloud",type=int, default = 300, help="Number of points to sample from point cloud")
    parser.add_argument("-g","--gui",type=bool,default = False)

    args = parser.parse_args()
    if not os.path.exists(args.data_dir):
        raise FileNotFoundError(args.data_dir)
    return args


# main function
if __name__ == '__main__':
    args = make_args()
    robot_name = args.robot
    data_dir = args.data_dir
    scene_id = args.scene_id
    scene_type = args.scene_type
    out_dir = args.out_dir
    pc_count = args.point_cloud
    gui = args.gui
    TOTAL_SCENES = args.end - args.start
    if scene_type == 'tabletop':
        standoff_distance = -0.05
        standoff_offset = -10
        ik_collision_avoidance = True
        ik_collision_threshold = 5
        interpolate = True
        orderings = ["nearest_first", "random"]
    else:
        print('unsupported scene type:', scene_type)
        sys.exit(1)
    # define the standoff pose for collision checking
    offset = -0.01

    # load config file
    root_dir = get_root_dir()
    config_file = os.path.join(
        root_dir, 'data', 'configs', f'{robot_name}.yaml')
    if not os.path.exists(config_file):
        print(f'robot {robot_name} not supported', config_file)
        sys.exit(1)
    cfg = load_yaml(config_file)['robot_cfg']
    # print(cfg)

    # load robot model
    robot_model_dir = os.path.join(
        root_dir, 'data', 'robots', cfg['robot_name'])
    urdf_filename = os.path.join(root_dir, cfg['urdf_robot_path'])
    with contextlib.redirect_stdout(io.StringIO()):
        robot = GTORobotModel(robot_model_dir,
                              urdf_filename=urdf_filename,
                              time_derivs=[0, 1],
                              param_joints=cfg['param_joints'],
                              collision_link_names=cfg['collision_link_names'])

    # load robot gripper model
    urdf_filename_gripper = os.path.join(root_dir, cfg['urdf_gripper_path'])
    gripper_model = GTORobotModel(
        robot_model_dir, urdf_filename=urdf_filename_gripper)

    # create the table environment
    with contextlib.redirect_stdout(io.StringIO()):
        env = SceneReplicaEnv(urdf_filename, data_dir, robot_name, scene_type,gui=gui)
    meta_dir = os.path.join(data_dir, out_dir, "metadata")
    
    # Initialize planner
    # print('Initialize planner')
    with contextlib.redirect_stdout(io.StringIO()):
        planner = GTOPlanner(robot, cfg['link_ee'], cfg['link_gripper'],
                             standoff_distance=standoff_distance,
                             standoff_offset=standoff_offset)
    with contextlib.redirect_stdout(io.StringIO()):
        ik_solver = IKSolver(
            robot, cfg['link_ee'], cfg['link_gripper'], collision_avoidance=ik_collision_avoidance)


    gripper_links = ["panda_hand", "panda_leftfinger", "panda_rightfinger"]


    base_pos, base_ori = p.getBasePositionAndOrientation(env.robot._id)
    tf_base = pose_to_transform(p,base_pos, base_ori)
    range_start = args.start
    range_end = args.end
    os.makedirs(meta_dir, exist_ok=True)
    
    existing_files = [
        f for f in os.listdir(meta_dir)
        if f.endswith(".json") and f[:-5].isdigit()
    ]
    existing_ids = set(int(f[:-5]) for f in existing_files)
    start_id = range_start
    for sid in range(range_start, range_end):
        if sid not in existing_ids:
            start_id = sid
            break
    else:
        print(f"Range {range_start}-{range_end} already complete.")
        sys.exit(0)
        
    with tqdm(total=range_end - range_start,
              initial=start_id - range_start,
              desc=f"Scenes {range_start}-{range_end}") as pbar:

        for scene_id in range(start_id, range_end):
            meta = env.setup_scene_data_collection(scene_id)

            scene_objects = meta["object_names"]     
            target_object = scene_objects[0]
            set_objects = set(scene_objects)

            for object_name in [target_object]:

                # Reset scene
                env.reset_scene(set_objects)
                rgba, depth, mask, cam_pose, intrinsic_matrix = env.get_observation()
                idx = env.object_uids[env.object_names.index(object_name)]
                target_mask = mask == idx
                base_pos, base_ori = p.getBasePositionAndOrientation(
                    env.robot._id)
                depth_pc = DepthPointCloud(
                    depth,
                    intrinsic_matrix,
                    cam_pose,
                    target_mask=None,
                    threshold=cfg['depth_threshold']
                )

                robot.setup_points_field(depth_pc.points)
                world_points = robot.workspace_points

                # --- obstacle SDF ---
                depth_obstacle = depth.copy()
                depth_obstacle[target_mask] = cfg['depth_threshold']

                depth_pc_obstacle = DepthPointCloud(
                    depth_obstacle,
                    intrinsic_matrix,
                    cam_pose,
                    target_mask,
                    threshold=cfg['depth_threshold']
                )

                sdf_cost_obstacle = depth_pc_obstacle.get_sdf_cost(
                    world_points)

                # --- object-only point cloud ---
                depth_obj = depth.copy()

                depth_pc_object = DepthPointCloud(
                    depth_obj,
                    intrinsic_matrix,
                    cam_pose,
                    target_mask=~target_mask,  
                    threshold=cfg['depth_threshold']
                )

                object_point_cloud = depth_pc_object.get_random_surface_points(
                    pc_count)
                object_point_cloud = np.array(object_point_cloud)

                sdf_cost_all = depth_pc.get_sdf_cost(world_points)

                json_file = os.path.join(meta_dir, f"{scene_id}.json")
                try:
                    with open(json_file, "r") as f:
                        all_data = json.load(f)
                        if not isinstance(all_data, dict):
                            raise ValueError
                except Exception:
                    all_data = {}

                all_data["scene_object"] = object_point_cloud.tolist()

                model_name = meta["model_name"]
                RT_grasps = load_grasps(data_dir, robot_name, model_name)
           

                pos, orn = env.get_object_pose(object_name)
                obj_pose = list(pos) + [orn[3], orn[0], orn[1], orn[2]]
                RT_obj = unpack_pose(obj_pose)

                # -------------------------------------------------
                # Collision check grasps
                # -------------------------------------------------
                RT_grasps_world = []
                for RT_g in RT_grasps:
                    RT = RT_obj @ RT_g
                    RT_off = RT @ env.robot.get_standoff_pose(
                        offset, cfg['axis_standoff'])

                    gripper_points, _ = gripper_model.compute_fk_surface_points(
                        cfg['gripper_open_offsets'], tf_base=RT_off
                    )
                    sdf_vals = depth_pc_obstacle.get_sdf(gripper_points)
                    if np.mean(sdf_vals < 0) <= 0.05:
                        RT_grasps_world.append(RT)

                if len(RT_grasps_world) == 0:
                    print("No solutions")
                    continue

                RT_grasps_world = np.array(RT_grasps_world)

                # -------------------------------------------------
                # IK
                # -------------------------------------------------
                with contextlib.redirect_stdout(io.StringIO()):
                    ik_solver.setup_optimization()
                q0 = np.array(env.robot.q()).reshape((-1, 1))

                q_solutions = []
                RT_grasps_base = []
                for RT in RT_grasps_world:
                    # RT_base = RT.copy()
                    # RT_base[:3, 3] -= env.base_position
                    base_pos, base_orn = p.getBasePositionAndOrientation(
                        env.robot._id)

                    R_base = np.array(
                        p.getMatrixFromQuaternion(base_orn)).reshape(3, 3)
                    t_base = np.array(base_pos)

                    RT_base = np.eye(4)
                    RT_base[:3, :3] = R_base.T @ RT[:3, :3]
                    RT_base[:3, 3] = R_base.T @ (RT[:3, 3] - t_base)
                    # RT_grasps_base.append(RT_base)
                    with contextlib.redirect_stdout(io.StringIO()):
                        q_sol, err_p, err_r, cost_c = ik_solver.solve_ik(
                            q0, RT_base, sdf_cost_obstacle, env.base_position
                        )
                    if err_p < 0.01 and err_r < 5 and cost_c < ik_collision_threshold:
                        q_solutions.append(q_sol)
                        RT_grasps_base.append(RT_base)

                if len(q_solutions) == 0:
                    print("No solutions found")
                    continue

                # RT_grasps_base = np.array(RT_grasps_base[:len(q_solutions)])
                q_solutions = np.array(q_solutions).T
                RT_grasps_base = np.array(RT_grasps_base)

                # -------------------------------------------------
                # Randomly subsample valid grasps using grasp_idx
                # -------------------------------------------------
                n_valid = RT_grasps_base.shape[0]
                rng = np.random.default_rng(
                    seed=scene_id)   # seeded → reproducible

                if n_valid > 1:
                    # Pick one grasp deterministically based on grasp_idx
                    grasp_idx = meta["grasp_idx"]
                    chosen = grasp_idx % n_valid              # safe wrap if fewer valid grasps
                    # shuffle valid grasps
                    perm = rng.permutation(n_valid)
                    chosen_i = perm[chosen]

                    RT_grasps_base = RT_grasps_base[[
                        chosen_i]]         # (1, 4, 4)
                    # (N_joints, 1)
                    q_solutions = q_solutions[:, [chosen_i]]
                # -------------------------------------------------
                # Plan
                # -------------------------------------------------
                qc = env.robot.q()
                with contextlib.redirect_stdout(io.StringIO()):
                    plan, _, _ = planner.plan_goalset(
                        qc, RT_grasps_base,
                        sdf_cost_all, sdf_cost_obstacle,
                        env.base_position,
                        q_solutions,
                        use_standoff=True,
                        axis_standoff=cfg['axis_standoff'],
                        interpolate=interpolate
                    )
                env.robot.execute_plan(plan)

                # -------------------------------------------------
                # Trajectory data + finger geometry
                # -------------------------------------------------
                q_plan = []
                robot_points_plan = []
                sdf_traj = []

                finger_midpoints = []
                left_finger_centers = []
                right_finger_centers = []

                tree = cKDTree(object_point_cloud)

                for t in range(plan.shape[1]):
                    q = plan[:, t]

                    left_pts = robot.compute_fk_link_surface_points(
                        q, "panda_leftfinger", tf_base=tf_base)
                    right_pts = robot.compute_fk_link_surface_points(
                        q, "panda_rightfinger", tf_base=tf_base)

                    left_c = left_pts.mean(axis=0)
                    right_c = right_pts.mean(axis=0)
                    mid = 0.5 * (left_c + right_c)

                    left_finger_centers.append(left_c.tolist())
                    right_finger_centers.append(right_c.tolist())
                    finger_midpoints.append(mid.tolist())

                    pts_all = np.concatenate([left_pts, right_pts], axis=0)
                    _, idxs = tree.query(pts_all)
                    sdf_vals = np.linalg.norm(np.array(object_point_cloud)[
                                              idxs] - pts_all, axis=1)

                    q_plan.append(q.tolist())
                    robot_points_plan.append(pts_all.tolist())
                    sdf_traj.append(sdf_vals.tolist())

                all_data["joints"] = q_plan
                all_data["finger_geometry"] = {
                    "finger_midpoint": finger_midpoints,
                }

                with open(json_file, "w") as f:
                    json.dump(all_data, f)

                # -------------------------------------------------
                # Finish episode
                # -------------------------------------------------
                env.robot.close_gripper()
                env.record_gripper_position()
                time.sleep(1.0)

                env.retract(cfg['retract_distance'])
                env.reset_objects(object_name)
                env.robot.retract()
            pbar.update(1)

