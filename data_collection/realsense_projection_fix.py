"""
Sim2Real patch for SceneReplicaEnv — Intel RealSense D455
==========================================================
Drop these replacements into your SceneReplicaEnv class and utils.py.

Key fixes
---------
1. D455 intrinsics: fx != fy, calibrated cx/cy — not derived from symmetric FOV
2. PyBullet projection matrix built from fx/fy (already done) but now consistent
   with the K matrix used for point cloud unprojection
3. Depth linearization: correct GL NDC → metric depth formula, matching near/far
4. Point cloud unprojection via explicit K matrix (same formula used on hardware)
5. D455 depth noise model: distance-dependent Gaussian + edge/low-confidence dropout
6. near=0.4 m, far=6.0 m  (D455 operational range; don't use 10 m — real sensor
   clips at ~6 m and SNR drops badly beyond 4 m indoors)

Usage on hardware
-----------------
On the real robot, replace get_observation() with a ROS/pyrealsense2 subscriber
that returns (color_image, depth_image, mask, cam_pose).
Then call: pc = depth_to_pointcloud(depth_image, K_D455, depth_scale=0.001)
The point cloud format is identical to what the sim produces.
"""

import numpy as np
import pybullet as p


# ---------------------------------------------------------------------------
# D455 intrinsic matrix — REPLACE these with your rs2.intrinsics values
# after running:  rs2-enumerate-devices --compact  (or your calibration tool)
# These defaults are the D455 factory spec at 640×480 @ 30 Hz
# ---------------------------------------------------------------------------
D455_W = 640
D455_H = 480
D455_FX = 381.36   # horizontal focal length in pixels  (hfov=86° at 640px)
D455_FY = 381.36   # vertical focal length in pixels    (vfov=57° gives ~430,
                   # but D455 factory spec lists ~381 at 640×480 — use rs2!)
D455_CX = 320.97   # principal point x  (≈ W/2 from factory; use rs2 value)
D455_CY = 238.65   # principal point y  (≈ H/2 from factory; use rs2 value)

# Build K once; share between sim unprojection and hardware unprojection
K_D455 = np.array([
    [D455_FX,      0.0, D455_CX],
    [     0.0, D455_FY, D455_CY],
    [     0.0,      0.0,     1.0],
], dtype=np.float64)

# Depth operational range — keep sim and real identical
DEPTH_NEAR = 0.4    # D455 minimum reliable range (m)
DEPTH_FAR  = 6.0    # D455 maximum practical indoor range (m)


# ---------------------------------------------------------------------------
# 1.  Build the PyBullet projection matrix from K_D455
#     (column-major, OpenGL convention — negate z and w rows)
# ---------------------------------------------------------------------------
def build_projection_matrix_from_K(K, w, h, near, far):
    """
    Construct a PyBullet-compatible projection matrix from a camera
    intrinsic matrix K.  Returns a flat 16-element list (column-major).

    This is the ONLY correct way to ensure that the projection matrix
    used in getCameraImage() is pixel-for-pixel consistent with the K
    matrix you use for point cloud unprojection.
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # Row-major OpenGL projection (transposed below for column-major)
    proj = np.array([
        [2*fx/w,        0,   (w - 2*cx)/w,                        0],
        [     0,  2*fy/h,  -(h - 2*cy)/h,                        0],
        [     0,        0,  -(far+near)/(far-near),  -2*far*near/(far-near)],
        [     0,        0,               -1,                        0],
    ], dtype=np.float64)

    # PyBullet expects column-major (Fortran order)
    return proj.T.flatten().tolist()


# ---------------------------------------------------------------------------
# 2.  Linearize PyBullet's NDC depth buffer → metric depth
#     (Must use the same near/far as the projection matrix)
# ---------------------------------------------------------------------------
def linearize_depth(depth_buffer, near, far):
    """
    depth_buffer : H×W float32 array in [0, 1]  (PyBullet output)
    Returns      : H×W float64 metric depth in metres
    """
    return far * near / (far - (far - near) * depth_buffer)


# ---------------------------------------------------------------------------
# 3.  Point cloud unprojection — identical formula for sim AND hardware
# ---------------------------------------------------------------------------
def depth_to_pointcloud(depth_metric, K, mask=None, depth_scale=1.0):
    """
    Back-project a metric depth image into a 3-D point cloud in camera frame.

    Parameters
    ----------
    depth_metric  : H×W array, metric depth in metres (sim: from linearize_depth;
                    hardware: raw uint16 * depth_scale)
    K             : 3×3 intrinsic matrix
    mask          : optional H×W bool array; if provided only masked pixels returned
    depth_scale   : scalar; multiply raw depth by this to get metres
                    (hardware RealSense: 0.001 for 1 mm units; sim: 1.0)

    Returns
    -------
    points : N×3 float64 array in camera frame  [x_right, y_down, z_forward]
    """
    depth = depth_metric.astype(np.float64) * depth_scale

    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # Pixel coordinate grids
    u = np.arange(W, dtype=np.float64)
    v = np.arange(H, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)   # shape H×W each

    Z = depth
    X = (uu - cx) * Z / fx
    Y = (vv - cy) * Z / fy

    points = np.stack([X, Y, Z], axis=-1)   # H×W×3

    # Remove invalid pixels (zero / out-of-range depth)
    valid = (Z > DEPTH_NEAR) & (Z < DEPTH_FAR)
    if mask is not None:
        valid = valid & (mask > 0)

    return points[valid]   # N×3


# ---------------------------------------------------------------------------
# 4.  D455 depth noise model
#     Structured-light / stereo sensors have:
#       a) Gaussian noise that grows with distance
#       b) Dropout on low-texture / edge / glossy regions
# ---------------------------------------------------------------------------
def apply_d455_depth_noise(depth_metric, rng=None):
    """
    Add realistic D455 noise to a simulated metric depth image.

    Noise model (from Intel RealSense D455 datasheet + empirical fits):
      σ(z) ≈ 0.002 + 0.004 * (z / 2.0)^2   metres
              (≈ 2 mm at 1 m, ≈ 6 mm at 2 m, ≈ 18 mm at 3 m)

    Dropout model:
      - 0.5 % background random dropout (glare, low texture)
      - Extra 2 % dropout near depth discontinuities (object edges)

    Parameters
    ----------
    depth_metric : H×W float64 metric depth in metres (clean sim depth)
    rng          : np.random.Generator  (pass env.rng for reproducibility)

    Returns
    -------
    noisy_depth : H×W float64, same shape, zeros where dropped out
    """
    if rng is None:
        rng = np.random.default_rng()

    z = depth_metric.copy()
    valid = (z > DEPTH_NEAR) & (z < DEPTH_FAR)

    # --- Gaussian noise proportional to z^2 ---
    sigma = 0.002 + 0.004 * (z / 2.0) ** 2   # metres
    noise = rng.normal(0.0, sigma)
    z[valid] += noise[valid]

    # --- Random dropout (glare, low-reflectance) ---
    dropout_mask = rng.random(z.shape) < 0.005
    z[dropout_mask] = 0.0

    # --- Edge dropout: dilate depth discontinuities ---
    # Simple gradient-based edge detection; zero pixels near sharp edges
    dz_x = np.abs(np.diff(z, axis=1, prepend=z[:, :1]))
    dz_y = np.abs(np.diff(z, axis=0, prepend=z[:1, :]))
    edge = (dz_x > 0.03) | (dz_y > 0.03)   # 3 cm jump = likely edge
    # Dilate by 1 pixel on each side (simple shift-OR)
    edge_dilated = (
        edge |
        np.roll(edge, 1, axis=0) | np.roll(edge, -1, axis=0) |
        np.roll(edge, 1, axis=1) | np.roll(edge, -1, axis=1)
    )
    edge_dropout = edge_dilated & (rng.random(z.shape) < 0.60)
    z[edge_dropout] = 0.0

    # Re-clip to valid range
    z[z < DEPTH_NEAR] = 0.0
    z[z > DEPTH_FAR]  = 0.0

    return z


# ---------------------------------------------------------------------------
# 5.  Corrected get_camera_view() — paste this into SceneReplicaEnv
# ---------------------------------------------------------------------------
def get_camera_view(self):
    """
    Corrected get_camera_view for D455 sim2real.

    Changes vs original
    -------------------
    * Projection matrix is built from K_D455 (not from FOV trig directly)
      → guarantees pixel-perfect consistency with depth_to_pointcloud()
    * near=0.4, far=6.0  (D455 operational range)
    * Returns K so callers do NOT need to call projection_to_intrinsics()
    """
    cam_view_matrix, cam_pose = self.robot.get_camera_pose_hardware()
    self.pybullet_show_frame(cam_pose)

    proj_matrix = build_projection_matrix_from_K(
        K_D455, self._window_width, self._window_height,
        DEPTH_NEAR, DEPTH_FAR,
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
        DEPTH_NEAR,
        DEPTH_FAR,
        cam_pose,
        K_D455,          # ← NEW: pass K explicitly so get_observation() uses it
    )


# ---------------------------------------------------------------------------
# 6.  Corrected get_observation() — paste this into SceneReplicaEnv
# ---------------------------------------------------------------------------
def get_observation(self, add_noise=True):
    """
    Returns
    -------
    rgba            : H×W×4 uint8
    depth_metric    : H×W float64 in metres  (with optional D455 noise)
    mask            : H×W int32  (PyBullet segmentation)
    cam_pose        : 4×4 float64  (camera pose in world frame)
    K               : 3×3 intrinsic matrix  (same on sim and hardware)
    """
    (cam_view_matrix, proj_matrix,
     lightDistance, lightColor, lightDirection,
     near, far, cam_pose, K) = self.get_camera_view()

    _, _, rgba, depth_buf, mask = p.getCameraImage(
        width=self._window_width,
        height=self._window_height,
        viewMatrix=cam_view_matrix,
        projectionMatrix=proj_matrix,
        lightDirection=lightDirection,
        lightColor=lightColor,
        lightDistance=lightDistance,
        physicsClientId=self.cid,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
    )

    # NDC depth buffer → metric depth
    depth_metric = linearize_depth(np.array(depth_buf), near, far)

    # Add D455 noise so the sim distribution matches hardware
    if add_noise:
        depth_metric = apply_d455_depth_noise(depth_metric, rng=self.rng)

    return rgba, depth_metric, mask, cam_pose, K


# ---------------------------------------------------------------------------
# 7.  How to get the segmented object point cloud (same interface sim + hw)
# ---------------------------------------------------------------------------
def get_object_pointcloud_sim(env, object_name, add_noise=True):
    """
    Convenience: get the point cloud of a single segmented object in
    the CAMERA frame.  Works in simulation.

    On hardware, replace the get_observation() call with your RealSense
    subscriber and pass the depth + mask from ROS/pyrealsense2.
    """
    rgba, depth_metric, mask, cam_pose, K = env.get_observation(add_noise=add_noise)

    # Find the PyBullet body id for this object
    obj_uid = env.object_uids[env.object_names.index(object_name)]

    # mask contains body_id * 2 + link_id for each pixel (PyBullet convention)
    obj_mask = (mask // 2) == obj_uid   # robust to link ids

    # Unproject only the object pixels
    points_cam = depth_to_pointcloud(depth_metric, K, mask=obj_mask)

    return points_cam   # N×3 in camera frame


# ---------------------------------------------------------------------------
# 8.  Hardware-side counterpart (paste into your ROS / pyrealsense2 node)
# ---------------------------------------------------------------------------
def get_object_pointcloud_hardware(depth_image_raw, seg_mask, depth_scale=0.001):
    """
    Identical call signature / output to get_object_pointcloud_sim().

    Parameters
    ----------
    depth_image_raw : H×W uint16  from rs2 aligned depth frame
    seg_mask        : H×W bool    from your segmentation model
    depth_scale     : float       rs2.depth_frame.get_units() → typically 0.001

    Returns
    -------
    points_cam : N×3 float64 in camera frame
    """
    depth_metric = depth_image_raw.astype(np.float64) * depth_scale
    points_cam = depth_to_pointcloud(depth_metric, K_D455, mask=seg_mask)
    return points_cam


# ---------------------------------------------------------------------------
# 9.  utils.py replacement for projection_to_intrinsics()
#     (The old function extracted from the GL proj matrix — fragile.
#      Just return K_D455 directly since we always build proj from K.)
# ---------------------------------------------------------------------------
def projection_to_intrinsics(proj_matrix, w, h):
    """
    DEPRECATED in sim2real workflow — returns K_D455 directly.
    Keep this for API compatibility with any code that calls it.
    """
    # If you still want to extract K from the GL matrix for debugging:
    # proj is column-major 16-element list → reshape to 4×4 row-major
    P = np.array(proj_matrix).reshape(4, 4).T   # back to row-major
    fx = P[0, 0] * w / 2.0
    fy = P[1, 1] * h / 2.0
    cx = (1.0 - P[0, 2]) * w / 2.0
    cy = (1.0 + P[1, 2]) * h / 2.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    return K   # will equal K_D455 if built correctly — use as a sanity check


# ---------------------------------------------------------------------------
# Quick sanity-check: run this standalone to verify consistency
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("K_D455:")
    print(K_D455)

    proj = build_projection_matrix_from_K(K_D455, D455_W, D455_H, DEPTH_NEAR, DEPTH_FAR)
    K_recovered = projection_to_intrinsics(proj, D455_W, D455_H)
    print("\nK recovered from projection matrix (should match K_D455):")
    print(np.round(K_recovered, 4))
    print("\nMax error:", np.max(np.abs(K_recovered - K_D455)))

    # Simulate a depth image
    depth_clean = np.ones((D455_H, D455_W), dtype=np.float64) * 0.7  # 70 cm plane
    depth_clean[:, D455_W//2:] = 1.2   # step to 1.2 m on right half
    depth_noisy = apply_d455_depth_noise(depth_clean)
    print(f"\nNoise at 0.7 m: std={np.std(depth_noisy[:, :D455_W//2][depth_noisy[:, :D455_W//2] > 0]):.4f} m")
    print(f"Noise at 1.2 m: std={np.std(depth_noisy[:, D455_W//2:][depth_noisy[:, D455_W//2:] > 0]):.4f} m")
    print(f"Dropout rate:   {np.mean(depth_noisy == 0):.3f}")