import os
import json
import numpy as np
import open3d as o3d

folder = "/home/keerthi/GraspTrajOpt/scenereplica_data/my_scenes/metadata"

# Load one file for testing
file = os.listdir(folder)[0]
file_path = os.path.join(folder, file)

with open(file_path, "r") as f:
    data = json.load(f)

# Convert to numpy arrays
robot_pts = np.array(data["robot_surface_points"])[40]  # shape (N,3)
scene_pts = np.array(data["scene_object"])          # shape (M,3)

sdf_values = np.array(data["sdf"])

print(robot_pts.shape)
print(scene_pts.shape)
print(sdf_values.shape)
# Create Open3D point clouds
robot_pcd = o3d.geometry.PointCloud()
robot_pcd.points = o3d.utility.Vector3dVector(robot_pts)
robot_pcd.paint_uniform_color([1, 0, 0])  # red

scene_pcd = o3d.geometry.PointCloud()
scene_pcd.points = o3d.utility.Vector3dVector(scene_pts)
scene_pcd.paint_uniform_color([0, 1, 0])  # green

# Visualize both
o3d.visualization.draw_geometries([robot_pcd, scene_pcd])
